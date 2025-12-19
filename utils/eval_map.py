import json
from collections import defaultdict

import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm

from utils.targets_and_decode import decode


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


def soft_nms_xywh(dets, iou_thr=0.5, sigma=0.5, score_thresh=0.01, topk=None):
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


@torch.no_grad()
def evaluate_map(model, dataloader, device, coco_gt_path,
                 score_thresh=0.3, tmp_json="tmp_dets.json",
                 nms_iou=0.5, nms_sigma=0.5, per_image_topk=50,
                 bump_topk_eval_to=100):
    """
    - score_thresh: 过滤低分框的阈值（在 Soft-NMS 之后应用）
    - per_image_topk: 每图最多保留多少个检测（Soft-NMS 后再截断）
    - bump_topk_eval_to: 若模型有 query_decoder.topk，则在评估阶段临时提升到该值
    """
    model.eval()
    results = []
    stats = defaultdict(float)

    coco_gt = COCO(coco_gt_path)



    old_topk = None
    if hasattr(model, "query_decoder") and hasattr(model.query_decoder, "topk"):
        old_topk = int(model.query_decoder.topk)
        model.query_decoder.topk = max(old_topk, int(bump_topk_eval_to))

    with torch.no_grad():
        for index, (images, _, img_id) in tqdm(enumerate(dataloader), total=len(dataloader), desc="val"):
            images = images.to(device)
            outputs = model(images)

            dets_batch = decode(outputs, target_size=(500, 500))

            for i, dets in enumerate(dets_batch):
              
                dets = soft_nms_xywh(dets, iou_thr=nms_iou, sigma=nms_sigma, score_thresh=0.1, topk=per_image_topk)
                
                dets = [d for d in dets if d[4] >= score_thresh]

                stats["n_images"] += 1
                stats["n_after_nms"] += len(dets)

                for x, y, w, h, score in dets:
                    results.append({
                        "image_id": int(img_id[i]),
                        "category_id": 0,
                        "bbox": [float(x), float(y), float(w), float(h)],
                        "score": float(score)
                    })

   
    if old_topk is not None:
        model.query_decoder.topk = old_topk

    
    with open(tmp_json, "w") as f:
        json.dump(results, f)

    if stats["n_images"] > 0:
        print(f"[STATS] mean preds/image after Soft-NMS: {stats['n_after_nms'] / stats['n_images']:.1f}  "
              f"score_thresh={score_thresh}")

    # COCO eval
    coco_dt = coco_gt.loadRes(tmp_json)
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    return coco_eval.stats[0]