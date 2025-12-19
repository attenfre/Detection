import math
import os
import torch
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import json

def coco_to_xyxy(bboxes):
    xyxy = []
    for box in bboxes:
        x, y, w, h = box
        xyxy.append([x, y, x + w, y + h])
    return xyxy

def gaussian2D(shape, sigma=1):
    m, n = [(ss - 1.) / 2. for ss in shape]
    y, x = np.ogrid[-m:m + 1, -n:n + 1]
    h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0
    return h


def draw_gaussian(heatmap, center, radius, k=1):
    diameter = 2 * radius + 1
    gaussian = gaussian2D((diameter, diameter), sigma=diameter / 6)

    x, y = int(center[0]), int(center[1])

    height, width = heatmap.shape[0:2]

    left, right = min(x, radius), min(width - x, radius + 1)
    top, bottom = min(y, radius), min(height - y, radius + 1)

    masked_heatmap = heatmap[y - top:y + bottom, x - left:x + right]
    masked_gaussian = gaussian[radius - top:radius + bottom,
                               radius - left:radius + right]
    if min(masked_gaussian.shape) > 0 and min(masked_heatmap.shape) > 0:
        torch.maximum(
            masked_heatmap,
            torch.tensor(masked_gaussian, dtype=masked_heatmap.dtype, device=masked_heatmap.device) * k,
            out=masked_heatmap)


def gaussian_radius(det_size, min_overlap=0.7):
    height, width = det_size

    a1 = 1
    b1 = (height + width)
    c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    sq1 = np.sqrt(b1 ** 2 - 4 * a1 * c1)
    r1 = (b1 - sq1) / 2

    a2 = 4
    b2 = 2 * (height + width)
    c2 = (1 - min_overlap) * width * height
    sq2 = np.sqrt(b2 ** 2 - 4 * a2 * c2)
    r2 = (b2 - sq2) / 2

    a3 = 4 * min_overlap
    b3 = -2 * min_overlap * (height + width)
    c3 = (min_overlap - 1) * width * height
    sq3 = np.sqrt(b3 ** 2 - 4 * a3 * c3)
    r3 = (b3 - sq3) / 2

    return min(r1, r2, r3)


def build_targets(bboxes, out_h, out_w, num_classes=1, min_radius=2, min_overlap=0.7):
    """
    bboxes: list of [cls_id, x1, y1, x2, y2] in feature map scale
    Heatmap radius: ensure at least `min_radius` to improve recall for tiny objects.
    """
    hm = torch.zeros((num_classes, out_h, out_w), dtype=torch.float32)

    for box in bboxes:
        cls_id, x1, y1, x2, y2 = box
        cls_id = int(cls_id)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = max(1e-6, x2 - x1), max(1e-6, y2 - y1)
        radius = gaussian_radius((math.ceil(h), math.ceil(w)), min_overlap=min_overlap)
        radius = max(min_radius, int(radius))

        draw_gaussian(hm[cls_id], (cx, cy), radius)

    return {"heatmap": hm}



class CenterNetDataset(torch.utils.data.Dataset):
    def __init__(self, img_dir, ann_path, input_size=(512, 512), train=True, num_classes=1):
        self.img_dir = img_dir
        self.train = train
        self.input_size = input_size
        self.num_classes = num_classes

        with open(ann_path, 'r') as f:
            self.anns = json.load(f)

        self.images = self.anns['images']
        self.annotations = self.anns['annotations']

        self.imgid_to_bboxes = {}
        for ann in self.annotations:
            img_id = ann['image_id']
            bbox = ann['bbox']
            cat_id = ann['category_id']
            if img_id not in self.imgid_to_bboxes:
                self.imgid_to_bboxes[img_id] = []
            self.imgid_to_bboxes[img_id].append((cat_id, *bbox))

        if train:
            self.transform = A.Compose([
                # 几何
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Affine(scale=(0.95, 1.05),
                         translate_percent=(0.02, 0.02),
                         rotate=(-3, 3), p=0.2),
                # 光照/对比度/伽马（适配亮底、低对比域）
                A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
                A.CLAHE(clip_limit=(1.0, 2.0), tile_grid_size=(8, 8), p=0.3),
                A.RandomGamma(gamma_limit=(80, 120), p=0.3),
                A.GaussianBlur(blur_limit=(3, 5), p=0.1),
                # 尺度/归一化
                A.Resize(input_size[0], input_size[1]),
                A.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ], bbox_params=A.BboxParams(
                format='coco',
                label_fields=['category_ids'],
                min_visibility=0.05,  # 框至少 20% 在图内
                clip=True  # 裁剪到边界
            ))
        else:
            self.transform = A.Compose([
                A.Resize(input_size[0], input_size[1]),
                A.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ], bbox_params=A.BboxParams(
                format='coco',
                label_fields=['category_ids'],
                min_visibility=0.0,
                clip=True
            ))
        self.out_h, self.out_w = input_size[0] // 4, input_size[1] // 4  # 128x128

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_info = self.images[idx]
        img_path = os.path.join(self.img_dir, img_info['file_name'])
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img_id = img_info['id']
        bboxes = self.imgid_to_bboxes.get(img_id, [])

        category_ids = [b[0] for b in bboxes]
        coco_bboxes = [b[1:] for b in bboxes]

        transformed = self.transform(image=img, bboxes=coco_bboxes, category_ids=category_ids)
        img = transformed['image']
        coco_bboxes = transformed['bboxes']
        category_ids = transformed['category_ids']

        # === 原图 500×500 绝对坐标 ===
        boxes_abs = coco_to_xyxy(coco_bboxes)  # 512 尺寸

        # 修改：将坐标转换到128x128特征图空间
        scale_x = self.out_w / transformed['image'].shape[2]
        scale_y = self.out_h / transformed['image'].shape[1]

        boxes_feat = []
        for cid, (x1, y1, x2, y2) in zip(category_ids, boxes_abs):
            # 缩放坐标到特征图尺寸
            x1_s = x1 * scale_x
            y1_s = y1 * scale_y
            x2_s = x2 * scale_x
            y2_s = y2 * scale_y
            boxes_feat.append([cid, x1_s, y1_s, x2_s, y2_s])

        # 使用修改后的输出尺寸
        target_dict = build_targets(boxes_feat, self.out_h, self.out_w,
                                    num_classes=self.num_classes, min_radius=2, min_overlap=0.7)

        # === transformer target (cxcywh, 归一化到 [0,1]) ===
        boxes_norm = []
        for (_,x1, y1, x2, y2) in boxes_feat:
            cx = (x1 + x2) / 2 / self.out_w
            cy = (y1 + y2) / 2 / self.out_h
            w  = (x2 - x1) / self.out_w
            h  = (y2 - y1) / self.out_h
            boxes_norm.append([cx, cy, w, h])

        if len(boxes_norm) > 0:
            target_dict["boxes"] = torch.tensor(boxes_norm, dtype=torch.float32)
        else:
            target_dict["boxes"] = torch.zeros((0, 4), dtype=torch.float32)

        if len(category_ids) > 0:
            labels_out = category_ids
        else:
            labels_out = []

        target_dict['labels'] = torch.tensor(labels_out, dtype=torch.long)

        return img, target_dict,img_id

def centernet_collate_fn(batch):
    imgs = []
    targets = []
    img_ids = []
    for img, target,img_id in batch:
        imgs.append(img)
        targets.append(target)
        img_ids.append(img_id)
    imgs = torch.stack(imgs, dim=0)

    return imgs, targets,img_ids