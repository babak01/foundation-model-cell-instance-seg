# src/data_utils.py
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
from PIL import Image
import torch


PathPair = Tuple[Path, Path]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def list_pngs(folder: Path) -> List[Path]:
    return sorted(folder.glob("*.png"))


def build_pairs(img_dir: Path, msk_dir: Path) -> Tuple[List[PathPair], List[str], List[str]]:
    """
    Pair images and masks by filename stem, and return:
      - pairs: list of (img_path, msk_path) for common stems
      - only_imgs: stems that have an image but no mask
      - only_msks: stems that have a mask but no image (orphans)
    """
    imgs = list_pngs(img_dir)
    msks = list_pngs(msk_dir)

    img_map: Dict[str, Path] = {p.stem: p for p in imgs}
    msk_map: Dict[str, Path] = {p.stem: p for p in msks}

    common = sorted(set(img_map.keys()) & set(msk_map.keys()))
    only_imgs = sorted(set(img_map.keys()) - set(msk_map.keys()))
    only_msks = sorted(set(msk_map.keys()) - set(img_map.keys()))

    pairs = [(img_map[s], msk_map[s]) for s in common]
    return pairs, only_imgs, only_msks


def read_rgb(path: Path) -> np.ndarray:
    """Read image as RGB uint8 array (H,W,3)."""
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.uint8)


def read_mask_rgb(path: Path) -> np.ndarray:
    """Read mask as RGB uint8 array (H,W,3)."""
    m = Image.open(path).convert("RGB")
    return np.array(m, dtype=np.uint8)


def rgb_mask_to_binary(mask_rgb: np.ndarray) -> np.ndarray:
    """
    BCCD masks are RGB but only contain black/white.
    Return binary mask {0,1} uint8 of shape (H,W).
    """
    if mask_rgb.ndim == 2:
        return (mask_rgb > 0).astype(np.uint8)
    return (mask_rgb[..., 0] > 0).astype(np.uint8)


def get_hw_from_path(path: Path) -> Tuple[int, int]:
    a = np.array(Image.open(path))
    return int(a.shape[0]), int(a.shape[1])
