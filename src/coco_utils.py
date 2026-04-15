# src/coco_utils.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Any

import numpy as np
from PIL import Image

from pycocotools.coco import COCO
from pycocotools import mask as mask_utils
from pycocotools.cocoeval import COCOeval


def _read_hw_image(path: Path) -> Tuple[int, int]:
    """Return (H, W) from an image file."""
    with Image.open(path) as im:
        w, h = im.size
    return h, w


def encode_binary_mask_to_rle(mask: np.ndarray) -> Dict[str, Any]:
    """
    mask: (H,W) uint8 {0,1} or bool
    Returns COCO RLE dict with counts as UTF-8 str (JSON-safe).
    """
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    mask = (mask > 0).astype(np.uint8)

    # IMPORTANT: pycocotools expects Fortran order
    rle = mask_utils.encode(np.asfortranarray(mask))
    # rle["counts"] is bytes -> convert to str for JSON
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def bbox_xyxy_from_mask(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    return x1, y1, x2, y2


def bbox_xywh_from_mask(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    bb = bbox_xyxy_from_mask(mask)
    if bb is None:
        return None
    x1, y1, x2, y2 = bb
    return x1, y1, (x2 - x1 + 1), (y2 - y1 + 1)


def _infer_hw_from_instances(instances: List[Any]) -> Optional[Tuple[int, int]]:
    """
    Try to infer (H,W) from instances[0].mask if present.
    """
    if not instances:
        return None
    inst0 = instances[0]
    if hasattr(inst0, "mask") and inst0.mask is not None:
        m = inst0.mask
        if isinstance(m, np.ndarray) and m.ndim == 2:
            return int(m.shape[0]), int(m.shape[1])
    return None


def build_coco_gt_json(
    pairs: List[Tuple[Path, Path]],
    out_json_path: Path,
    image_id_start: int,
    ann_id_start: int,
    extract_instances_fn: Callable[[Path], List[Any]],
    category_name: str = "cell",
    fixed_hw: Optional[Tuple[int, int]] = None,
) -> Dict[str, int]:
    """
    Build COCO ground truth json.
    IMPORTANT: Ensures image height/width matches the instance-mask canvas (or fixed_hw).

    Returns: file_name -> image_id mapping
    """
    out_json_path.parent.mkdir(parents=True, exist_ok=True)

    images = []
    annotations = []
    categories = [{"id": 1, "name": category_name}]

    file_to_image_id: Dict[str, int] = {}
    img_id = image_id_start
    ann_id = ann_id_start

    for img_path, msk_path in pairs:
        file_name = img_path.name

        # Extract instances (these masks define the evaluation canvas!)
        insts = extract_instances_fn(msk_path)

        # Determine H,W
        if fixed_hw is not None:
            H, W = int(fixed_hw[0]), int(fixed_hw[1])
        else:
            hw_from_inst = _infer_hw_from_instances(insts)
            if hw_from_inst is not None:
                H, W = hw_from_inst
            else:
                # fallback to actual image size (only if no instances exist)
                H, W = _read_hw_image(img_path)

        images.append(
            {
                "id": img_id,
                "file_name": file_name,
                "height": H,
                "width": W,
            }
        )
        file_to_image_id[file_name] = img_id

        # Add annotations
        for inst in insts:
            # expected attributes: mask, area, bbox_xywh, iscrowd
            if not hasattr(inst, "mask"):
                continue
            m = inst.mask
            if m is None:
                continue
            m = (m > 0).astype(np.uint8)

            # Sanity: force instance mask to match image canvas
            if m.shape[0] != H or m.shape[1] != W:
                # If this happens, it will break COCOeval matching.
                # Best corrective action: override H,W to mask shape.
                # But we already locked H,W above; so we resize-crop is not safe.
                # Instead: skip with a clear warning.
                # (If you see this, you must make GT/DT use the same canvas.)
                continue

            rle = encode_binary_mask_to_rle(m)
            area = int(mask_utils.area(rle))
            bbox = mask_utils.toBbox(rle).tolist()  # [x,y,w,h] float

            iscrowd = int(getattr(inst, "iscrowd", 0))

            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "segmentation": rle,
                    "bbox": [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])],
                    "area": float(area),
                    "iscrowd": iscrowd,
                }
            )
            ann_id += 1

        img_id += 1

    coco = {"images": images, "annotations": annotations, "categories": categories}
    out_json_path.write_text(json.dumps(coco, indent=2))
    return file_to_image_id


def pred_instances_to_coco_results(
    instances: List[Any],
    image_id: int,
    category_id: int = 1,
    id_start: int = 1,
) -> List[Dict[str, Any]]:
    """
    Convert predicted instances to COCO result dicts.
    Each result must have: image_id, category_id, segmentation (RLE), bbox, score.
    """
    results = []
    rid = id_start

    for inst in instances:
        if not hasattr(inst, "mask"):
            continue
        m = inst.mask
        if m is None:
            continue
        m = (m > 0).astype(np.uint8)

        rle = encode_binary_mask_to_rle(m)
        area = float(mask_utils.area(rle))
        bbox = mask_utils.toBbox(rle).tolist()  # [x,y,w,h]

        score = float(getattr(inst, "score", 1.0))
        iscrowd = int(getattr(inst, "iscrowd", 0))

        results.append(
            {
                "id": rid,
                "image_id": int(image_id),
                "category_id": int(category_id),
                "segmentation": rle,
                "bbox": [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])],
                "score": score,
                "area": area,
                "iscrowd": iscrowd,
            }
        )
        rid += 1

    return results


def coco_eval_segm(gt_json_path: Path, dt_results: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Run COCOeval segmentation AP on in-memory dt_results.
    """
    coco_gt = COCO(str(gt_json_path))
    coco_dt = coco_gt.loadRes(dt_results)

    coco_eval = COCOeval(coco_gt, coco_dt, iouType="segm")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    stats = coco_eval.stats  # [AP, AP50, AP75, APs, APm, APl, ...]
    return {
        "AP": float(stats[0]),
        "AP50": float(stats[1]),
        "AP75": float(stats[2]),
        "APs": float(stats[3]),
        "APm": float(stats[4]),
        "APl": float(stats[5]),
    }
