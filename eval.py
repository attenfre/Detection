import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  
import json
import torch
import argparse
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm
from models.glia_tranformer_heatmap import GliaTransformerCenter_DETRHead
from data.dataset import CenterNetDataset,centernet_collate_fn
from utils.targets_and_decode import decode
import cv2
import numpy as np
def _iou_xywh(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = aw * ah + bw * bh - inter + 1e-6
    return inter / ua


def soft_nms_xywh(dets, iou_thr=0.5, sigma=0.5, score_thresh=0.5, topk=None):
    """
    Gaussian Soft-NMS for [x,y,w,h,score] list.
    Returns list filtered & resorted by updated scores (desc), optionally truncated to topk.
    """
    if not dets:
        return dets
    dets = [list(d) for d in dets]
    dets.sort(key=lambda d: d[4], reverse=True)
    kept = []

    while dets:
        best = dets.pop(0)
        bx = best[:4]
        for j in range(len(dets)):
            iou = _iou_xywh(bx, dets[j][:4])
            dets[j][4] = dets[j][4] * torch.exp(torch.tensor(-(iou ** 2) / sigma))
  
        dets = [d for d in dets if d[4] >= score_thresh]
        kept.append(best)

    kept.sort(key=lambda d: d[4], reverse=True)
    if topk is not None:
        kept = kept[:topk]
    return kept

def export_coco(model, dataloader,score_thresh, target_size=(500,500), out_json="preds.json",nms_iou=0.5, nms_sigma=0.5, per_image_topk=100):
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    coco = []
    for imgs,_,img_id in tqdm(dataloader, desc="test"):
        imgs = imgs.to(device)
        outputs = model(imgs)
        heatmap= outputs['heatmap'].squeeze().detach().cpu().numpy()

        heatmap_normalized = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min()) * 255
        heatmap_uint8 = heatmap_normalized.astype(np.uint8)


        cv2.imwrite('heatmap.png', heatmap_uint8)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        cv2.imwrite('heatmap_colored.png', heatmap_colored)
        dets_batch = decode(outputs, target_size=target_size)
        for i, dets in enumerate(dets_batch):
            dets = soft_nms_xywh(dets, iou_thr=nms_iou, sigma=nms_sigma, score_thresh=0.5, topk=per_image_topk)
            dets = [d for d in dets if d[4] >= score_thresh]
            for x, y, w, h, score in dets:
                coco.append({
                    "image_id": int(img_id[i]),
                    "category_id": 0,
                    "bbox": [float(x), float(y), float(w), float(h)],
                    "score": float(score)
                    })
    with open(out_json, "w") as f:
        json.dump(coco, f)
    print(f"Saved predictions to {out_json}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to config file")
    parser.add_argument("--weights", type=str, default="runs/end_GFAP_best_model_map.pth", help="Path to trained model weights")
    parser.add_argument("--out_json", type=str, default="runs/eval_OurModel_finally_ALDH1L1_test_03557_cohort_12.json", help="Output JSON path")
    args = parser.parse_args()


    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)



    val_dataset = CenterNetDataset(
        cfg["data"]["test_images"],
        cfg["data"]["test_json"],
        train=False
    )
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=4,collate_fn=centernet_collate_fn)


    model = GliaTransformerCenter_DETRHead(num_classes=1,topk=80,transformer_cfg=cfg["model"]['transformer'])
    model.load_state_dict(torch.load(args.weights))


    export_coco(model, val_loader,0.6,
                target_size=(500, 500),
                out_json=args.out_json,)
