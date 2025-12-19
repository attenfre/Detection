import torch

def decode(outputs, target_size=(500, 500), mode="cxcywh", scale_wh=1.0):

    boxes = outputs["pred_boxes"]              # (B,N,4)
    probs = outputs["pred_scores"].softmax(-1)[..., 1]  # (B,N)

    Ht, Wt = target_size
    b1, b2, b3, b4 = boxes.unbind(-1)

    if mode == "cxcywh":
        cx, cy, w, h = b1, b2, b3 * scale_wh, b4 * scale_wh
        x = (cx - 0.5 * w) * Wt
        y = (cy - 0.5 * h) * Ht
        w = w * Wt
        h = h * Ht
    elif mode == "xywh":
        x = b1 * Wt
        y = b2 * Ht
        w = (b3 * scale_wh) * Wt
        h = (b4 * scale_wh) * Ht
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    # 起点裁到图内
    x = torch.clamp(x, 0, Wt - 1)
    y = torch.clamp(y, 0, Ht - 1)

    # 宽高下界 & 不越界
    w = torch.clamp(w, min=1e-4)
    h = torch.clamp(h, min=1e-4)
    max_w = torch.clamp((Wt - 1) - x, min=1e-4)
    max_h = torch.clamp((Ht - 1) - y, min=1e-4)
    w = torch.minimum(w, max_w)
    h = torch.minimum(h, max_h)

    dets = torch.stack([x, y, w, h, probs], dim=-1)
    return [d.detach().cpu().tolist() for d in dets]
