# src/instance_utils.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

import numpy as np
import cv2


@dataclass
class Instance:
    mask: np.ndarray          # bool (H,W)
    bbox_xywh: Tuple[int,int,int,int]  # (x,y,w,h)
    area: int
    iscrowd: int              # 0/1
    score: Optional[float] = None  # for predictions


def touches_image_border(x: int, y: int, w: int, h: int, H: int, W: int) -> bool:
    """True if bbox touches any border."""
    return (x <= 0) or (y <= 0) or (x + w >= W) or (y + h >= H)


def connected_components_instances(
    bin_mask: np.ndarray,
    min_area: int,
    max_area: Optional[int],
    keep_edge_objects: bool,
    mark_large_as_crowd: bool,
    scores_map: Optional[np.ndarray] = None,
) -> List[Instance]:
    """
    Extract instances via connected components from a binary mask.

    Args:
      bin_mask: uint8 {0,1} (H,W)
      min_area: drop components smaller than this
      max_area: if not None, components larger than this are either dropped or marked crowd
      keep_edge_objects: keep components touching border (recommended for segmentation)
      mark_large_as_crowd: if True, large components become iscrowd=1 instead of dropped
      scores_map: optional float map (H,W) in [0,1] for per-instance score (mean inside component)

    Returns:
      list of Instance objects
    """
    if bin_mask.dtype != np.uint8:
        bin_mask = bin_mask.astype(np.uint8)
    bin_mask = (bin_mask > 0).astype(np.uint8)

    H, W = bin_mask.shape
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)

    out: List[Instance] = []
    for cid in range(1, num_labels):
        x, y, w, h, area = stats[cid]
        x, y, w, h, area = int(x), int(y), int(w), int(h), int(area)

        if area < min_area:
            continue

        if not keep_edge_objects and touches_image_border(x, y, w, h, H, W):
            continue

        # crowd / large clamp behavior
        iscrowd = 0
        if (max_area is not None) and (area > max_area):
            if mark_large_as_crowd:
                iscrowd = 1
            else:
                continue

        comp = (labels == cid)
        score = None
        if scores_map is not None:
            # Mean probability inside component
            vals = scores_map[comp]
            score = float(vals.mean()) if vals.size > 0 else 0.0

        out.append(
            Instance(
                mask=comp,
                bbox_xywh=(x, y, w, h),
                area=area,
                iscrowd=iscrowd,
                score=score,
            )
        )
    return out


def union_dice_iou(pred_bin: np.ndarray, gt_bin: np.ndarray, eps: float = 1e-6) -> Dict[str, float]:
    """
    Compute Dice/IoU on union masks (semantic).
    pred_bin, gt_bin: uint8/bool (H,W)
    """
    p = (pred_bin > 0)
    g = (gt_bin > 0)
    inter = float((p & g).sum())
    p_sum = float(p.sum())
    g_sum = float(g.sum())
    union = float((p | g).sum())

    dice = (2.0 * inter + eps) / (p_sum + g_sum + eps)
    iou = (inter + eps) / (union + eps)
    return {"dice": float(dice), "iou": float(iou)}
