import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


# ------------------------
# Heatmap focal loss
# ------------------------
def heatmap_focal_loss(pred, gt, alpha=2.0, beta=4.0):
    """
    pred: (B,1,H,W) after sigmoid
    gt  : (B,1,H,W) in {0,1} with gaussian targets allowed in (0,1)
    """
    pos_inds = gt.eq(1).float()
    neg_inds = gt.lt(1).float()

    pred = pred.clamp(min=1e-6, max=1 - 1e-6)

    pos_loss = - (1 - pred) ** alpha * pos_inds * pred.log()
    neg_loss = - (1 - gt) ** beta * pred ** alpha * neg_inds * (1 - pred).log()

    num_pos = pos_inds.float().sum()
    pos_loss = pos_loss.sum()
    neg_loss = neg_loss.sum()

    if num_pos == 0:
        return neg_loss
    else:
        return (pos_loss + neg_loss) / num_pos


# ------------------------
# Focal Cross Entropy for BG/FG
# ------------------------
class FocalCrossEntropy(nn.Module):
    """
    alpha: (alpha_bg, alpha_fg)
    logits: (N,2), target: (N,) in {0,1}
    """
    def __init__(self, alpha=(0.1, 0.9), gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha_bg = float(alpha[0])
        self.alpha_fg = float(alpha[1])
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, target):
        log_prob = F.log_softmax(logits, dim=-1)
        prob = log_prob.exp()
        idx = torch.arange(logits.size(0), device=logits.device)
        logpt = log_prob[idx, target]
        pt = prob[idx, target]

        alpha_t = torch.where(
            target == 1,
            torch.full_like(pt, self.alpha_fg),
            torch.full_like(pt, self.alpha_bg)
        )
        loss = - alpha_t * (1.0 - pt).pow(self.gamma) * logpt
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ------------------------
# Box utilities
# ------------------------
def _cxcywh_to_xyxy_safe(box):
    """
    box: (..., 4) in cx,cy,w,h (normalized or absolute)
    returns: (..., 4) x1,y1,x2,y2 with guaranteed ordering
    """
    cx, cy, w, h = box.unbind(-1)
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    x1, x2 = torch.minimum(x1, x2), torch.maximum(x1, x2)
    y1, y2 = torch.minimum(y1, y2), torch.maximum(y1, y2)
    return torch.stack([x1, y1, x2, y2], dim=-1)


def box_ciou_pairwise(boxes1, boxes2):
    """
    boxes1: (N,4) cxcywh
    boxes2: (M,4) cxcywh
    returns: (N,M) CIoU
    """
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((boxes1.size(0), boxes2.size(0)))

    b1 = _cxcywh_to_xyxy_safe(boxes1)  # (N,4)
    b2 = _cxcywh_to_xyxy_safe(boxes2)  # (M,4)

    # IoU
    inter_lt = torch.max(b1[:, None, :2], b2[:, :2])
    inter_rb = torch.min(b1[:, None, 2:], b2[:, 2:])
    inter_wh = (inter_rb - inter_lt).clamp(min=0)
    inter = inter_wh[..., 0] * inter_wh[..., 1]

    w1 = (b1[:, 2] - b1[:, 0]).clamp(min=1e-6)
    h1 = (b1[:, 3] - b1[:, 1]).clamp(min=1e-6)
    w2 = (b2[:, 2] - b2[:, 0]).clamp(min=1e-6)
    h2 = (b2[:, 3] - b2[:, 1]).clamp(min=1e-6)

    area1 = w1 * h1
    area2 = w2 * h2
    union = area1[:, None] + area2 - inter
    iou = inter / union.clamp(min=1e-6)

    # enclosing box diagonal
    enc_lt = torch.min(b1[:, None, :2], b2[:, :2])
    enc_rb = torch.max(b1[:, None, 2:], b2[:, 2:])
    enc_wh = (enc_rb - enc_lt).clamp(min=0)
    c2 = (enc_wh[..., 0] ** 2 + enc_wh[..., 1] ** 2).clamp(min=1e-6)

    # center distance
    ctr1 = (b1[:, 2:] + b1[:, :2]) * 0.5           # (N,2)
    ctr2 = (b2[:, 2:] + b2[:, :2]) * 0.5           # (M,2)
    rho2 = ((ctr1[:, None, :] - ctr2) ** 2).sum(-1)

    # aspect ratio penalty
    v = (4.0 / (math.pi ** 2)) * torch.pow(torch.atan(w1[:, None] / h1[:, None]) - torch.atan(w2 / h2), 2)
    with torch.no_grad():
        alpha = v / (1 - iou + v + 1e-6)

    ciou = iou - rho2 / c2 - alpha * v
    return ciou


def box_ciou_aligned(boxes1, boxes2):
    """
    aligned CIoU: boxes1[k] with boxes2[k]
    boxes1: (K,4) cxcywh
    boxes2: (K,4) cxcywh
    returns: (K,)
    """
    if boxes1.numel() == 0:
        return boxes1.new_zeros((0,))

    b1 = _cxcywh_to_xyxy_safe(boxes1)  # (K,4)
    b2 = _cxcywh_to_xyxy_safe(boxes2)  # (K,4)

    # IoU
    lt = torch.max(b1[:, :2], b2[:, :2])
    rb = torch.min(b1[:, 2:], b2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, 0] * wh[:, 1]

    w1 = (b1[:, 2] - b1[:, 0]).clamp(min=1e-6)
    h1 = (b1[:, 3] - b1[:, 1]).clamp(min=1e-6)
    w2 = (b2[:, 2] - b2[:, 0]).clamp(min=1e-6)
    h2 = (b2[:, 3] - b2[:, 1]).clamp(min=1e-6)

    area1 = w1 * h1
    area2 = w2 * h2
    union = (area1 + area2 - inter).clamp(min=1e-6)
    iou = inter / union

    # enclosing box diagonal
    enc_lt = torch.min(b1[:, :2], b2[:, :2])
    enc_rb = torch.max(b1[:, 2:], b2[:, 2:])
    enc_wh = (enc_rb - enc_lt).clamp(min=0)
    c2 = (enc_wh[:, 0] ** 2 + enc_wh[:, 1] ** 2).clamp(min=1e-6)

    # center distance
    ctr1 = (b1[:, 2:] + b1[:, :2]) * 0.5
    ctr2 = (b2[:, 2:] + b2[:, :2]) * 0.5
    rho2 = ((ctr1 - ctr2) ** 2).sum(-1)

    # aspect ratio penalty
    v = (4.0 / (math.pi ** 2)) * torch.pow(torch.atan(w1 / h1) - torch.atan(w2 / h2), 2)
    with torch.no_grad():
        alpha = v / (1 - iou + v + 1e-6)

    ciou = iou - rho2 / c2 - alpha * v
    return ciou


# ------------------------
# Hungarian Matcher（center-aware）
# ------------------------
class HungarianMatcher(nn.Module):
    def __init__(self, cost_class=3, cost_bbox=5, cost_giou=4, cost_center=4):
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        self.cost_center = cost_center
        # 由 loss 在 forward 前设置，用于引入 query 的 anchor 位置 (B,N,2)∈[0,1]
        self.query_pos = None

    def forward(self, pred_boxes, pred_logits, targets):
        B, N, _ = pred_boxes.shape
        indices = []
        qp = self.query_pos
        for b in range(B):
            tgt_boxes = targets["boxes"][b]  # (M,4) in [0,1] cxcywh
            if len(tgt_boxes) == 0:
                indices.append((torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)))
                continue

            # Classification cost: negative of foreground prob
            out_prob = pred_logits[b].softmax(-1)[:, 1]  # (N,)
            cost_class = -out_prob[:, None]              # (N,1)

            out_bbox = pred_boxes[b]
            cost_bbox = torch.cdist(out_bbox, tgt_boxes, p=1)           # (N,M)
            cost_giou = -box_ciou_pairwise(out_bbox, tgt_boxes)         # (N,M)

            # center-aware cost
            if qp is not None:
                qp_b = qp[b]                               # (N,2)
                tgt_ctr = tgt_boxes[:, :2]                 # (M,2)
                cost_center = torch.cdist(qp_b, tgt_ctr, p=1)
            else:
                cost_center = 0.0

            C = (self.cost_class * cost_class
                 + self.cost_bbox * cost_bbox
                 + self.cost_giou * cost_giou
                 + self.cost_center * cost_center)
            C = C.to(torch.float32)
            bad = ~torch.isfinite(C)
            if bad.any():
                C[bad] = 1e9
            C = C.detach().cpu().numpy()
            
            i, j = linear_sum_assignment(C)
            indices.append((torch.as_tensor(i, dtype=torch.long), torch.as_tensor(j, dtype=torch.long)))
        return indices


# ------------------------
# Total Loss
# ------------------------
class CenterTransformerLoss(nn.Module):
    def __init__(self, w_hm=0.2, w_cls=1.0, w_l1=6.0, w_iou=2.0,
                 focal_alpha=(0.25, 0.75), focal_gamma=1.5):
        super().__init__()
        self.matcher = HungarianMatcher()
        self.w_hm = w_hm
        self.w_cls = w_cls
        self.w_l1 = w_l1
        self.w_iou = w_iou
        self.cls_loss_fn = FocalCrossEntropy(alpha=focal_alpha, gamma=focal_gamma)

    def forward(self, outputs, targets):
        """
        outputs:
            heatmap: (B,1,H,W) logits
            pred_boxes: (B,N,4) cxcywh (logits or normalized)
            pred_scores: (B,N,2) logits
            query_pos: (B,N,2) optional, normalized [0,1]
        targets:
            heatmap: (B,1,H,W)
            boxes: list[Tensor(M_i,4)] in [0,1] cxcywh
        """
        # ---- heatmap loss ----
        pred_hm = outputs["heatmap"]
        gt_hm   = targets["heatmap"]
        hm_loss = heatmap_focal_loss(torch.sigmoid(pred_hm), gt_hm)

        # ---- boxes / logits ----
        pred_boxes = outputs["pred_boxes"]     # (B,N,4)
        pred_logits = outputs["pred_scores"]   # (B,N,2)


        self.matcher.query_pos = outputs.get("query_pos", None)

        # ---- matching ----
        indices = self.matcher(pred_boxes, pred_logits, targets)

        # ---- classification + box losses (normalized by total positives) ----
        B, N, _ = pred_boxes.shape
        cls_loss = pred_boxes.new_tensor(0.0)
        sum_l1   = pred_boxes.new_tensor(0.0)
        sum_iou  = pred_boxes.new_tensor(0.0)
        num_pos_total = 0

        pos_probs = []  # for logging: matched positive prob per image

        for b, (src_idx, tgt_idx) in enumerate(indices):
            labels = torch.zeros(N, dtype=torch.long, device=pred_boxes.device)

            if len(src_idx) > 0:
                labels[src_idx] = 1

                src_boxes = pred_boxes[b][src_idx]
                tgt_boxes = targets["boxes"][b][tgt_idx]  # normalized cxcywh

                # L1 (sum, not mean)
                l1 = F.l1_loss(src_boxes, tgt_boxes, reduction="none")  # (K,4)
                weight = torch.tensor([1.0, 1.0, 1.5, 1.5], device=l1.device)
                sum_l1 = sum_l1 + (l1 * weight).sum()

                # IoU (sum of (1 - CIoU))
                ciou = box_ciou_aligned(src_boxes, tgt_boxes)           # (K,)
                sum_iou = sum_iou + (1.0 - ciou).sum()

                num_pos_total += len(src_idx)

                with torch.no_grad():
                    p = pred_logits[b].softmax(-1)[src_idx, 1]
                    if p.numel() > 0:
                        pos_probs.append(p.mean())

            # classification focal (sum over batch; avg later)
            cls_loss = cls_loss + self.cls_loss_fn(pred_logits[b], labels)

        # normalize
        denom = max(num_pos_total, 1)
        l1_loss  = sum_l1  / denom
        iou_loss = sum_iou / denom
        cls_loss = cls_loss / B

        # logging helpers
        if len(pos_probs) > 0:
            pos_prob = torch.stack(pos_probs).mean()
        else:
            pos_prob = pred_boxes.new_tensor(0.0)
        avg_ciou = 1.0 - iou_loss.detach()

        total = self.w_hm * hm_loss + self.w_cls * cls_loss + self.w_l1 * l1_loss + self.w_iou * iou_loss
        return total, {
            "hm_loss": float(hm_loss),
            "cls_loss": float(cls_loss),
            "l1_loss": float(l1_loss),
            "iou_loss": float(iou_loss),
            "pos_prob": float(pos_prob),
            "avg_ciou": float(avg_ciou)
        }
