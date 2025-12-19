
import torch
from tqdm import tqdm

def merge_targets(targets, device):
    return {
        "boxes": [t["boxes"].to(device) for t in targets],    
        "labels": [t["labels"].to(device) for t in targets],
        "heatmap": torch.stack([t["heatmap"].to(device) for t in targets])  # (B,1,H,W)
    }

def centernet_train_one_epoch(model, data_loader, optimizer, device, criterion, grad_clip=None, scheduler=None):
    model.train()
    total_loss = 0.0

    for i, (images, targets, _) in tqdm(enumerate(data_loader), desc='train', total=len(data_loader)):
        images = images.to(device)
        for t in targets:
            for k, v in t.items():
                if torch.is_tensor(v):
                    t[k] = v.to(device)

        outputs = model(images)

        batched_targets = merge_targets(targets, device)
        loss, loss_dict = criterion(outputs, batched_targets)

        optimizer.zero_grad()
        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()


        if scheduler is not None:
            scheduler.step()


        if (i+1) % 200 == 0:
            msg = (f"[Iter {i+1}] total={loss.item():.4f} "
                   f"hm={loss_dict.get('hm_loss', 0.0):.4f} "
                   f"cls={loss_dict.get('cls_loss', 0.0):.4f} "
                   f"l1={loss_dict.get('l1_loss', 0.0):.4f} "
                   f"iou={loss_dict.get('iou_loss', 0.0):.4f}"
                   f'avg-iou={loss_dict.get('avg_ciou',0.0):.4f}')
            if len(optimizer.param_groups) >= 2:
                lr0 = optimizer.param_groups[0]['lr']
                lr1 = optimizer.param_groups[1]['lr']
                msg += f" | lr={lr0:.2e}/{lr1:.2e}"
            else:
                msg += f" | lr={optimizer.param_groups[0]['lr']:.2e}"

            with torch.no_grad():
                if "pred_scores" in outputs:
                    probs = outputs["pred_scores"].softmax(-1)[..., 1]
                    msg += f" | mean query fg prob = {probs.mean().item():.4f}"
            if "pos_prob" in loss_dict:
                msg += f" | matched pos prob = {loss_dict['pos_prob']:.4f}"

            print(msg)

        total_loss += loss.item()
    return total_loss / len(data_loader)


@torch.no_grad()
def evaluate(model, data_loader, device, criterion):
    model.eval()
    total_loss = 0.0

    for i, (images, targets, _) in tqdm(enumerate(data_loader), desc='val', total=len(data_loader)):
        images = images.to(device)
        for t in targets:
            for k, v in t.items():
                if torch.is_tensor(v):
                    t[k] = v.to(device)

        outputs = model(images)

        batched_targets = merge_targets(targets, device)
        loss, loss_dict = criterion(outputs, batched_targets)
        total_loss += loss.item()
    return total_loss / len(data_loader)

