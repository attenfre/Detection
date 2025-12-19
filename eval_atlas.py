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

import pandas as pd

import torch

def box_cxcywh_to_xyxy(boxes):
    # cx,cy,w,h → x1,y1,x2,y2
    x_c, y_c, w, h = boxes.unbind(-1)
    x1 = x_c - 0.5 * w
    y1 = y_c - 0.5 * h
    x2 = x_c + 0.5 * w
    y2 = y_c + 0.5 * h
    return torch.stack([x1, y1, x2, y2], dim=-1)

def box_iou(boxes1, boxes2):
    """
    boxes1: (N,4), boxes2: (M,4) in [x1,y1,x2,y2]
    return: (N,M) IoU
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # (N,M,2)
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # (N,M,2)

    wh = (rb - lt).clamp(min=0)  # (N,M,2)
    inter = wh[:, :, 0] * wh[:, :, 1]  # (N,M)

    union = area1[:, None] + area2 - inter
    iou = inter / union.clamp(min=1e-6)
    return iou

def match_queries_to_gt_iou(pred_boxes, gt_boxes, gt_labels, iou_thresh=0.3):
    """
    用 IoU 最大匹配 query 和 GT
    pred_boxes: (K,4) cxcywh
    gt_boxes: (M,4) cxcywh
    gt_labels: (M,)
    return:
        matched_labels: (K,)
        matched_ious:   (K,)
    """
    if gt_boxes.numel() == 0:
        return (
            torch.full((pred_boxes.size(0),), -1, dtype=torch.long),
            torch.zeros((pred_boxes.size(0),), dtype=torch.float32),
        )

    pred_xyxy = box_cxcywh_to_xyxy(pred_boxes)  # (K,4)
    gt_xyxy = box_cxcywh_to_xyxy(gt_boxes)      # (M,4)

    ious = box_iou(pred_xyxy, gt_xyxy)          # (K,M)
    max_iou, max_idx = ious.max(dim=1)          # (K,)

    matched_labels = []
    for i, iou_val in enumerate(max_iou):
        if iou_val >= iou_thresh:
            matched_labels.append(gt_labels[max_idx[i]])
        else:
            matched_labels.append(-1)

    return torch.tensor(matched_labels, dtype=torch.long), max_iou

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to config file")
    parser.add_argument("--weights", type=str, default="runs/end_ALDH1L1_best_model_map.pth", help="Path to trained model weights")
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    output_path = "embeddings.jsonl"

    model.eval()
    with torch.no_grad(), open(output_path, "w") as f:
        for imgs, targets, img_ids in tqdm(val_loader):
            imgs = imgs.to(device)
            outputs = model(imgs)

            embeds = outputs["query_embed"].cpu()  # (B,K,256)
            preds = outputs["pred_scores"].softmax(-1)[..., 1].cpu()  # (B,K)
            pred_boxes = outputs["pred_boxes"].cpu()  # (B,K,4)

            B, K, D = embeds.shape
            for b in range(B):
                img_id = str(img_ids[b])

                gt_boxes = targets[b]["boxes"].cpu() if "boxes" in targets[b] else torch.zeros((0, 4))
                gt_labels = targets[b]["labels"].cpu().tolist() if "labels" in targets[b] else []

                matched_gt, matched_ious = match_queries_to_gt_iou(
                    pred_boxes[b], gt_boxes, gt_labels, iou_thresh=0.3
                )

                for k in range(K):
                    vec = embeds[b, k].tolist()
                    pred_label = 1 if preds[b, k] > 0.36 else 0
                    gt_label = int(matched_gt[k])+1 if len(matched_gt) > 0 else 0
                    iou_val = float(matched_ious[k].item())

                    record = {
                        "id": f"{img_id}_q{k}",
                        "vector": vec,
                        "pred_label": pred_label,
                        "gt_label": gt_label,
                        "iou": iou_val,  
                        "img_id": img_id,
                        "query_id": k
                    }
                    f.write(json.dumps(record) + "\n")
