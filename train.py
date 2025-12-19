import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE" 

import torch
import yaml
import random
import numpy as np
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import OneCycleLR, SequentialLR, LinearLR
from utils.loss import CenterTransformerLoss
from utils.eval_map import evaluate_map
from models.glia_tranformer_heatmap import GliaTransformerCenter_DETRHead
from data.dataset import CenterNetDataset, centernet_collate_fn
from engine import centernet_train_one_epoch, evaluate


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main(cfg_path):
    with open(cfg_path, 'r') as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg['experiment']['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 数据集
    dcfg = cfg['data']
    train_dataset = CenterNetDataset(
        dcfg["train_images"], dcfg["train_json"],
        input_size=(512, 512), train=True
    )
    val_dataset = CenterNetDataset(
        dcfg["val_images"], dcfg["val_json"],
        input_size=(512, 512), train=False
    )

    train_loader = DataLoader(train_dataset, batch_size=cfg['training']['batch_size'],
                              shuffle=True, num_workers=4, drop_last=True, collate_fn=centernet_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=cfg['training']['batch_size'],
                            shuffle=False, num_workers=4, collate_fn=centernet_collate_fn)

    mcfg = cfg['model']
    # 模型
    model = GliaTransformerCenter_DETRHead(
        num_classes=1,
        transformer_cfg=mcfg['transformer']
    ).to(device)

    # 损失函数
    criterion = CenterTransformerLoss(
        w_hm=2, w_cls=1.0, w_l1=6.0, w_iou=2.0,
        focal_alpha=(0.25, 0.75), focal_gamma=1.5
    ).to(device)

    print(f"Trainable params: {count_params(model) / 1e6:.2f}M")

    tcfg = cfg['training']
    base_lr = float(tcfg['learning_rate'])

    # 参数组：骨干/其他 vs 检测头（cls_head/box_head）使用 2x LR
    head_names = ["query_decoder.cls_head", "query_decoder.box_head"]
    head_params, other_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(hn in n for hn in head_names):
            head_params.append(p)
        else:
            other_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": base_lr},
            {"params": head_params, "lr": base_lr * 2.0},
        ],
        weight_decay=float(tcfg["weight_decay"])
    )

    max_lrs = [base_lr, base_lr * 2.0]
    scheduler = OneCycleLR(
        optimizer,
        max_lr=max_lrs,
        epochs=int(tcfg['epochs']),
        steps_per_epoch=len(train_loader),
        pct_start=0.3,
        anneal_strategy='cos',
        div_factor=25,
        final_div_factor=1e4
    )

    out_dir = cfg['logging']['out_dir']
    os.makedirs(out_dir, exist_ok=True)
    best_val_map = 0.0
    patience = int(tcfg['early_stop_patience'])
    wait = 0

    # 冻结骨干（可选）
    freeze_epochs = int(tcfg.get('freeze_backbone_epochs', 0))
    backbone_modules = [model.enc1, model.enc2]
    if freeze_epochs > 0:
        for m in backbone_modules:
            for p in m.parameters():
                p.requires_grad = False

    # 训练循环
    for epoch in range(1, int(tcfg['epochs']) + 1):
        if freeze_epochs > 0 and epoch == freeze_epochs + 1:
            for m in backbone_modules:
                for p in m.parameters():
                    p.requires_grad = True

        print(f"Epoch {epoch}:------------------------------------------------------------------- ")
     
        train_loss = centernet_train_one_epoch(model, train_loader, optimizer, device, criterion,
                                               grad_clip=1.0, scheduler=scheduler)
        val_loss = evaluate(model, val_loader, device, criterion)
        val_map = evaluate_map(model, val_loader, device, dcfg["val_json"])
        print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, val_mAP={val_map:.4f}")
        print('---------------------------------------------------------------------------------')

        if val_map > best_val_map:
            best_val_map = val_map
            torch.save(model.state_dict(), os.path.join(out_dir, "end_ALDH1L1_best_model_map.pth"))
            print(f"Best test map: {val_map:.4f}")
            wait = 0
        else:
            wait += 1

        if wait >= patience:
            print("Early stopping triggered.")
            break



if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/default.yaml")
    args = ap.parse_args()
    main(args.config)

