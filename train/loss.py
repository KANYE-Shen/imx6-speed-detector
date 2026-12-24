"""Single-object losses and paired IoU in normalized image coordinates."""

import torch
from torch import nn


def cxcywh_to_xyxy(boxes):
    center = boxes[:, :2]
    half_size = boxes[:, 2:].clamp_min(0) * 0.5
    return torch.cat((center - half_size, center + half_size), dim=1)


def paired_iou(pred, target, generalized=False, eps=1e-7):
    """Return one IoU (or GIoU) per aligned pair of [cx, cy, w, h] boxes."""
    a = cxcywh_to_xyxy(pred.float())
    b = cxcywh_to_xyxy(target.float())

    def area(lo, hi):
        size = (hi - lo).clamp_min(0)
        return size[:, 0] * size[:, 1]

    a1, a2 = a[:, :2], a[:, 2:]
    b1, b2 = b[:, :2], b[:, 2:]
    intersection = area(torch.maximum(a1, b1), torch.minimum(a2, b2))
    union = area(a1, a2) + area(b1, b2) - intersection
    iou = intersection / union.clamp_min(eps)
    if not generalized:
        return iou
    enclosure = area(torch.minimum(a1, b1), torch.maximum(a2, b2))
    return iou - (enclosure - union).clamp_min(0) / enclosure.clamp_min(eps)


class DualHeadDetectionLoss(nn.Module):
    def __init__(self, cls_weight=1.0, smooth_l1_weight=3.0, giou_weight=2.0, label_smoothing=0.05):
        super().__init__()
        self.cls_weight = cls_weight
        self.smooth_l1_weight = smooth_l1_weight
        self.giou_weight = giou_weight
        self.classification = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.regression = nn.SmoothL1Loss()

    def forward(self, cls_logits, bbox_pred, target_cls, target_bbox):
        cls = self.classification(cls_logits, target_cls)
        fg_mask = target_cls > 0
        if fg_mask.any():
            pred, target = bbox_pred[fg_mask], target_bbox[fg_mask]
            smooth_l1 = self.regression(pred, target)
            giou = (1.0 - paired_iou(pred, target, generalized=True)).mean()
        else:
            # Explicit zero gradients even for batches containing only negatives.
            smooth_l1 = giou = bbox_pred.sum() * 0.0
        total = self.cls_weight * cls + self.smooth_l1_weight * smooth_l1 + self.giou_weight * giou
        return total, {"total": total.detach(), "cls": cls.detach(),
                       "smooth_l1": smooth_l1.detach(), "giou": giou.detach()}
