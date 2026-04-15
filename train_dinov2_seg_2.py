# train_dinov2_seg_2.py
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Tuple, List, Dict, Optional

import numpy as np
import cv2
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Prefer src/config.py as the "main" config; allow config2 to override/extend
from src.data_utils import set_seed, build_pairs, read_rgb, read_mask_rgb, rgb_mask_to_binary
from src.instance_utils import connected_components_instances, union_dice_iou, Instance
from src.coco_utils import build_coco_gt_json, pred_instances_to_coco_results, coco_eval_segm

try:
    import src.config as cfg_base
except Exception:
    cfg_base = None

try:
    import src.config2 as cfg2
except Exception:
    cfg2 = None


def _get(name: str, default):
    if cfg2 is not None and hasattr(cfg2, name):
        return getattr(cfg2, name)
    if cfg_base is not None and hasattr(cfg_base, name):
        return getattr(cfg_base, name)
    return default


# -------------------------
# Paths
# -------------------------
DATA_ROOT = Path("BCCD")
TRAIN_IMG_DIR = DATA_ROOT / "train" / "original"
TRAIN_MSK_DIR = DATA_ROOT / "train" / "mask"
TEST_IMG_DIR  = DATA_ROOT / "test"  / "original"
TEST_MSK_DIR  = DATA_ROOT / "test"  / "mask"

OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True, parents=True)


# -------------------------
# Config knobs
# -------------------------
INPUT_SIZE = int(_get("INPUT_SIZE", 896))
BATCH_SIZE = int(_get("BATCH_SIZE", 1))
NUM_WORKERS = int(_get("NUM_WORKERS", 0))
DEVICE_STR = str(_get("DEVICE", "cuda"))

SEED = int(_get("SEED", 1337))

# GT instance filtering
MIN_AREA = int(_get("MIN_AREA", 300))
MAX_AREA = int(_get("MAX_AREA", 38540))
KEEP_EDGE_OBJECTS = bool(_get("KEEP_EDGE_OBJECTS", True))
MARK_LARGE_AS_CROWD = bool(_get("MARK_LARGE_AS_CROWD", True))

# Train schedule
EPOCHS_WARMUP = int(_get("EPOCHS_WARMUP", 1))
EPOCHS_FINETUNE = int(_get("EPOCHS_FINETUNE", 3))
LR_HEAD = float(_get("LR_HEAD", 3e-4))
LR_BACKBONE = float(_get("LR_BACKBONE", 3e-5))
WEIGHT_DECAY = float(_get("WEIGHT_DECAY", 1e-4))

# Prediction thresholds + filtering (for DT instances)
PRED_THRESHOLD = float(_get("PRED_THRESHOLD", 0.5))
PRED_MIN_AREA = int(_get("PRED_MIN_AREA", 50))
PRED_MAX_AREA = _get("PRED_MAX_AREA", None)
PRED_MAX_AREA = None if PRED_MAX_AREA in (None, "None") else int(PRED_MAX_AREA)

# Watershed + boundary suppression instance extraction
USE_WATERSHED = bool(_get("USE_WATERSHED", True))
MORPH_K = int(_get("MORPH_K", 3))
MORPH_OPEN_ITERS = int(_get("MORPH_OPEN_ITERS", 1))
MORPH_CLOSE_ITERS = int(_get("MORPH_CLOSE_ITERS", 1))

WS_SEED_THR = float(_get("WS_SEED_THR", 0.45))
WS_BG_DILATE_ITERS = int(_get("WS_BG_DILATE_ITERS", 2))

BOUNDARY_SUPPRESS_ALPHA = float(_get("BOUNDARY_SUPPRESS_ALPHA", 0.65))
USE_PRED_DISTANCE_FOR_SEEDS = bool(_get("USE_PRED_DISTANCE_FOR_SEEDS", True))

# auxiliary losses weights
LAMBDA_BOUNDARY = float(_get("LAMBDA_BOUNDARY", 0.6))
LAMBDA_DISTANCE = float(_get("LAMBDA_DISTANCE", 0.3))

BOUNDARY_POS_WEIGHT = float(_get("BOUNDARY_POS_WEIGHT", 6.0))

# Interpretation matching
MATCH_IOU_THR = float(_get("MATCH_IOU_THR", 0.50))


# -------------------------
# Resize + pad to square (image + maps)
# -------------------------
def resize_and_pad_to_square(
    img: np.ndarray,
    maps: Dict[str, np.ndarray],
    size: int
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    H, W = img.shape[:2]
    scale = size / float(max(H, W))
    newH = int(round(H * scale))
    newW = int(round(W * scale))

    img_r = cv2.resize(img, (newW, newH), interpolation=cv2.INTER_LINEAR)

    maps_r: Dict[str, np.ndarray] = {}
    for k, m in maps.items():
        if k in ("mask", "boundary"):
            interp = cv2.INTER_NEAREST
        elif k == "dist":
            interp = cv2.INTER_LINEAR
        else:
            interp = cv2.INTER_LINEAR
        maps_r[k] = cv2.resize(m, (newW, newH), interpolation=interp)

    pad_top = (size - newH) // 2
    pad_bottom = size - newH - pad_top
    pad_left = (size - newW) // 2
    pad_right = size - newW - pad_left

    img_p = cv2.copyMakeBorder(
        img_r, pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )

    maps_p: Dict[str, np.ndarray] = {}
    for k, m in maps_r.items():
        border_val = 0.0 if m.dtype != np.uint8 else 0
        maps_p[k] = cv2.copyMakeBorder(
            m, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=border_val
        )

    img_f = (img_p.astype(np.float32) / 255.0).transpose(2, 0, 1)  # CHW
    out_maps: Dict[str, np.ndarray] = {}
    for k, m in maps_p.items():
        out_maps[k] = m.astype(np.float32)[None, ...]

    return img_f, out_maps


def resize_mask_to_square(mask01: np.ndarray, size: int) -> np.ndarray:
    H, W = mask01.shape[:2]
    scale = size / float(max(H, W))
    newH = int(round(H * scale))
    newW = int(round(W * scale))

    m_r = cv2.resize(mask01, (newW, newH), interpolation=cv2.INTER_NEAREST)

    pad_top = (size - newH) // 2
    pad_bottom = size - newH - pad_top
    pad_left = (size - newW) // 2
    pad_right = size - newW - pad_left

    m_p = cv2.copyMakeBorder(
        m_r, pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT, value=0
    )
    return (m_p > 0).astype(np.uint8)


# -------------------------
# Augment (image + mask only)
# -------------------------
def random_augment(img: np.ndarray, mask01: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if random.random() < 0.5:
        img = img[:, ::-1].copy()
        mask01 = mask01[:, ::-1].copy()
    if random.random() < 0.5:
        img = img[::-1, :].copy()
        mask01 = mask01[::-1, :].copy()

    if random.random() < 0.7:
        angle = random.uniform(-15, 15)
        H, W = img.shape[:2]
        M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, 1.0)
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        mask01 = cv2.warpAffine(mask01, M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    if random.random() < 0.7:
        alpha = random.uniform(0.9, 1.1)
        beta  = random.uniform(-10, 10)
        img = np.clip(alpha * img.astype(np.float32) + beta, 0, 255).astype(np.uint8)

    return img, mask01


# -------------------------
# Boundary map + distance map GT
# -------------------------
def make_boundary_map(mask01: np.ndarray) -> np.ndarray:
    m = (mask01 > 0).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    grad = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, k)
    return (grad > 0).astype(np.uint8)

def make_distance_map(mask01: np.ndarray) -> np.ndarray:
    m = (mask01 > 0).astype(np.uint8)
    if m.sum() == 0:
        return np.zeros_like(m, dtype=np.float32)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5).astype(np.float32)
    mx = float(dist.max() + 1e-6)
    return (dist / mx).astype(np.float32)


# -------------------------
# Dataset
# -------------------------
class BccdSegWithAuxDataset(Dataset):
    def __init__(self, pairs: List[Tuple[Path, Path]], input_size: int, augment: bool):
        self.pairs = pairs
        self.input_size = input_size
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx: int):
        img_p, msk_p = self.pairs[idx]
        img = read_rgb(img_p)
        mask_rgb = read_mask_rgb(msk_p)
        mask01 = rgb_mask_to_binary(mask_rgb)

        if self.augment:
            img, mask01 = random_augment(img, mask01)

        boundary01 = make_boundary_map(mask01)
        dist01 = make_distance_map(mask01)

        img_f, maps_f = resize_and_pad_to_square(
            img,
            maps={"mask": mask01, "boundary": boundary01, "dist": dist01},
            size=self.input_size
        )

        return {
            "image": torch.from_numpy(img_f),
            "mask": torch.from_numpy(maps_f["mask"]),
            "boundary": torch.from_numpy(maps_f["boundary"]),
            "dist": torch.from_numpy(maps_f["dist"]),
            "img_path": str(img_p),
            "msk_path": str(msk_p),
            "file_name": img_p.name
        }


# -------------------------
# DINOv2 backbone loader
# -------------------------
def load_dinov2_encoder(model_name: str = "dinov2_vits14"):
    return torch.hub.load("facebookresearch/dinov2", model_name, pretrained=True)

def extract_patch_tokens(encoder, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
    out = encoder.forward_features(x)

    if isinstance(out, dict):
        if "x_norm_patchtokens" in out:
            tokens = out["x_norm_patchtokens"]
        elif "x_prenorm" in out:
            t = out["x_prenorm"]
            tokens = t[:, 1:, :]
        else:
            found = None
            for v in out.values():
                if torch.is_tensor(v) and v.ndim == 3:
                    found = v
                    break
            if found is None:
                raise RuntimeError("Could not find patch tokens in encoder output keys: " + str(out.keys()))
            tokens = found
    else:
        tokens = out

    B, N, C = tokens.shape
    Hp = int(math.sqrt(N))
    Wp = Hp
    if Hp * Wp != N:
        raise RuntimeError(f"Patch token count N={N} is not a perfect square; cannot reshape.")
    return tokens, Hp, Wp


# -------------------------
# Strong decoder + multi-head outputs
# -------------------------
class ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, p: int = 1, groups: int = 8):
        super().__init__()
        g = min(groups, out_ch)
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p)
        self.gn = nn.GroupNorm(num_groups=g, num_channels=out_ch)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.gn(self.conv(x)))

class StrongDecoder(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.stem = nn.Sequential(
            ConvGNAct(in_dim, 256),
            ConvGNAct(256, 256),
        )
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvGNAct(256, 128),
            ConvGNAct(128, 128),
        )
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvGNAct(128, 96),
            ConvGNAct(96, 96),
        )
        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvGNAct(96, 64),
            ConvGNAct(64, 64),
        )
        self.refine = nn.Sequential(
            ConvGNAct(64, 64),
            ConvGNAct(64, 64),
        )

    def forward(self, feat_patch: torch.Tensor, out_hw: Tuple[int, int]) -> torch.Tensor:
        x = self.stem(feat_patch)
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.refine(x)
        x = F.interpolate(x, size=out_hw, mode="bilinear", align_corners=False)
        return x

class DinoV2MultiHeadSeg(nn.Module):
    def __init__(self, encoder: nn.Module, embed_dim: int):
        super().__init__()
        self.encoder = encoder
        self.decoder = StrongDecoder(embed_dim)

        self.seg_head = nn.Sequential(ConvGNAct(64, 64), nn.Conv2d(64, 1, kernel_size=1))
        self.boundary_head = nn.Sequential(ConvGNAct(64, 64), nn.Conv2d(64, 1, kernel_size=1))
        self.dist_head = nn.Sequential(ConvGNAct(64, 64), nn.Conv2d(64, 1, kernel_size=1))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        tokens, Hp, Wp = extract_patch_tokens(self.encoder, x)
        B, N, C = tokens.shape
        feat_patch = tokens.permute(0, 2, 1).contiguous().view(B, C, Hp, Wp)

        shared = self.decoder(feat_patch, out_hw=(x.shape[-2], x.shape[-1]))

        seg_logits = self.seg_head(shared)
        boundary_logits = self.boundary_head(shared)

        dist_logits = self.dist_head(shared)
        dist_pred = torch.sigmoid(dist_logits)

        return {"seg": seg_logits, "boundary": boundary_logits, "dist": dist_pred}


# -------------------------
# Losses
# -------------------------
def dice_loss_from_probs(probs: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    num = 2.0 * (probs * targets).sum(dim=(2, 3)) + eps
    den = (probs + targets).sum(dim=(2, 3)) + eps
    return (1.0 - (num / den)).mean()

def dice_loss_with_logits(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    return dice_loss_from_probs(probs, targets, eps=eps)


# -------------------------
# Watershed + boundary suppression instance extraction
# -------------------------
def _mask_to_instance(mask01: np.ndarray, score_map: Optional[np.ndarray], iscrowd: int = 0) -> Instance:
    ys, xs = np.where(mask01 > 0)
    if len(xs) == 0:
        return Instance(mask=mask01.astype(np.uint8), bbox_xywh=(0, 0, 0, 0), area=0, score=0.0, iscrowd=iscrowd)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bbox = (x0, y0, x1 - x0, y1 - y0)
    area = int(mask01.sum())
    score = 1.0 if score_map is None else float(score_map[mask01 > 0].mean())
    return Instance(mask=mask01.astype(np.uint8), bbox_xywh=bbox, area=area, score=score, iscrowd=iscrowd)

def probmaps_to_instances_watershed(
    prob_fg: np.ndarray,
    prob_boundary: Optional[np.ndarray],
    prob_dist: Optional[np.ndarray],
    img_rgb_uint8: Optional[np.ndarray] = None
) -> List[Instance]:
    prob_adj = prob_fg
    if prob_boundary is not None:
        prob_adj = prob_fg * (1.0 - BOUNDARY_SUPPRESS_ALPHA * prob_boundary)
        prob_adj = np.clip(prob_adj, 0.0, 1.0)

    bin_mask = (prob_adj >= PRED_THRESHOLD).astype(np.uint8)

    if MORPH_OPEN_ITERS > 0 or MORPH_CLOSE_ITERS > 0:
        k = np.ones((MORPH_K, MORPH_K), np.uint8)
        if MORPH_OPEN_ITERS > 0:
            bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, k, iterations=MORPH_OPEN_ITERS)
        if MORPH_CLOSE_ITERS > 0:
            bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, k, iterations=MORPH_CLOSE_ITERS)

    if bin_mask.sum() == 0:
        return []

    if USE_PRED_DISTANCE_FOR_SEEDS and (prob_dist is not None):
        seed_src = prob_dist
    else:
        dist = cv2.distanceTransform(bin_mask, cv2.DIST_L2, 5)
        seed_src = dist / (dist.max() + 1e-6)

    sure_fg = (seed_src >= WS_SEED_THR).astype(np.uint8)
    if sure_fg.sum() == 0:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
        insts = []
        for cid in range(1, num_labels):
            area = int(stats[cid, 4])
            if area < PRED_MIN_AREA:
                continue
            m = (labels == cid).astype(np.uint8)
            insts.append(_mask_to_instance(m, prob_adj, iscrowd=0))
        return insts

    num_markers, markers = cv2.connectedComponents(sure_fg)
    markers = markers.astype(np.int32) + 1

    k = np.ones((MORPH_K, MORPH_K), np.uint8)
    sure_bg = cv2.dilate(bin_mask, k, iterations=WS_BG_DILATE_ITERS)
    unknown = (sure_bg - sure_fg).astype(np.uint8)
    markers[unknown == 1] = 0

    if img_rgb_uint8 is None:
        base = (prob_adj * 255.0).clip(0, 255).astype(np.uint8)
        ws_img = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    else:
        ws_img = img_rgb_uint8.copy()

    ws_markers = cv2.watershed(ws_img, markers)

    insts: List[Instance] = []
    labels_u = np.unique(ws_markers)
    for lab in labels_u:
        if lab < 2:
            continue
        m = (ws_markers == lab).astype(np.uint8)
        area = int(m.sum())
        if area < PRED_MIN_AREA:
            continue
        insts.append(_mask_to_instance(m, prob_adj, iscrowd=0))

    return insts


# -------------------------
# Train/eval loops
# -------------------------
@torch.no_grad()
def eval_semantic(model, loader, device) -> Dict[str, float]:
    model.eval()
    dices, ious = [], []
    for batch in loader:
        x = batch["image"].to(device)
        y = batch["mask"].to(device)

        out = model(x)
        probs = torch.sigmoid(out["seg"])
        pred = (probs >= 0.5).float()

        for i in range(x.size(0)):
            p = pred[i, 0].cpu().numpy().astype(np.uint8)
            g = y[i, 0].cpu().numpy().astype(np.uint8)
            m = union_dice_iou(p, g)
            dices.append(m["dice"])
            ious.append(m["iou"])

    return {"dice": float(np.mean(dices)), "iou": float(np.mean(ious))}


@torch.no_grad()
def predict_instances_for_coco(model, loader, device, file_to_image_id: Dict[str, int]) -> List[Dict]:
    model.eval()
    all_results: List[Dict] = []

    for batch in loader:
        x = batch["image"].to(device)
        file_names = batch["file_name"]

        out = model(x)
        prob_fg = torch.sigmoid(out["seg"]).cpu().numpy()
        prob_bd = torch.sigmoid(out["boundary"]).cpu().numpy()
        prob_dt = out["dist"].cpu().numpy()

        for b in range(prob_fg.shape[0]):
            fg = prob_fg[b, 0]
            bd = prob_bd[b, 0]
            dt = prob_dt[b, 0]

            img_rgb = (batch["image"][b].cpu().numpy().transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)

            insts = probmaps_to_instances_watershed(
                prob_fg=fg,
                prob_boundary=bd,
                prob_dist=dt,
                img_rgb_uint8=img_rgb
            )

            image_id = file_to_image_id[file_names[b]]
            all_results.extend(pred_instances_to_coco_results(insts, image_id=image_id))

    return all_results


def train_one_epoch(model, loader, optimizer, device) -> float:
    model.train()
    total_loss = 0.0
    n = 0

    bce_seg = nn.BCEWithLogitsLoss()
    bce_bd = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([BOUNDARY_POS_WEIGHT], device=device))
    smooth_l1 = nn.SmoothL1Loss()

    for batch in loader:
        x = batch["image"].to(device)
        y = batch["mask"].to(device)
        yb = batch["boundary"].to(device)
        yd = batch["dist"].to(device)

        optimizer.zero_grad(set_to_none=True)

        out = model(x)
        seg_logits = out["seg"]
        bd_logits = out["boundary"]
        dist_pred = out["dist"]

        loss_seg = 0.5 * bce_seg(seg_logits, y) + 0.5 * dice_loss_with_logits(seg_logits, y)
        loss_bd = 0.5 * bce_bd(bd_logits, yb) + 0.5 * dice_loss_with_logits(bd_logits, yb)
        loss_dt = smooth_l1(dist_pred, yd)

        loss = loss_seg + LAMBDA_BOUNDARY * loss_bd + LAMBDA_DISTANCE * loss_dt

        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * x.size(0)
        n += x.size(0)

    return total_loss / max(1, n)


# -------------------------
# Main
# -------------------------
def main():
    set_seed(SEED)

    device = torch.device("cuda" if (DEVICE_STR == "cuda" and torch.cuda.is_available()) else "cpu")
    print("Device:", device)

    train_pairs, _, train_orphan_msks = build_pairs(TRAIN_IMG_DIR, TRAIN_MSK_DIR)
    test_pairs,  _, test_orphan_msks  = build_pairs(TEST_IMG_DIR,  TEST_MSK_DIR)

    if train_orphan_msks:
        print(f"⚠️ Ignoring {len(train_orphan_msks)} orphan train masks (no matching image).")
    if test_orphan_msks:
        print(f"⚠️ Ignoring {len(test_orphan_msks)} orphan test masks (no matching image).")

    idx = np.arange(len(train_pairs))
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)

    val_ratio = 0.15
    n_val = int(len(idx) * val_ratio)
    val_idx = idx[:n_val]
    trn_idx = idx[n_val:]

    train_split = [train_pairs[i] for i in trn_idx]
    val_split = [train_pairs[i] for i in val_idx]
    test_split = test_pairs

    print("Train:", len(train_split), "Val:", len(val_split), "Test:", len(test_split))
    print(f"INPUT_SIZE={INPUT_SIZE}  BATCH_SIZE={BATCH_SIZE}")

    ds_train = BccdSegWithAuxDataset(train_split, INPUT_SIZE, augment=True)
    ds_val   = BccdSegWithAuxDataset(val_split, INPUT_SIZE, augment=False)

    dl_train = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    dl_val   = DataLoader(ds_val, batch_size=1, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    encoder = load_dinov2_encoder("dinov2_vits14").to(device)

    with torch.no_grad():
        dummy = torch.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), device=device)
        out = encoder.forward_features(dummy)
        if isinstance(out, dict) and "x_norm_patchtokens" in out:
            embed_dim = out["x_norm_patchtokens"].shape[-1]
        elif isinstance(out, dict) and "x_prenorm" in out:
            embed_dim = out["x_prenorm"].shape[-1]
        else:
            embed_dim = 384

    print("DINOv2 embed dim:", embed_dim)

    model = DinoV2MultiHeadSeg(encoder, embed_dim=embed_dim).to(device)

    # Phase A: freeze backbone
    for p in model.encoder.parameters():
        p.requires_grad = False

    head_params = list(model.decoder.parameters()) + \
                  list(model.seg_head.parameters()) + \
                  list(model.boundary_head.parameters()) + \
                  list(model.dist_head.parameters())

    optimizer = torch.optim.AdamW(
        [{"params": head_params, "lr": LR_HEAD}],
        weight_decay=WEIGHT_DECAY
    )

    print("\n=== Phase A: Warmup (backbone frozen) ===")
    for epoch in range(EPOCHS_WARMUP):
        loss = train_one_epoch(model, dl_train, optimizer, device)
        val_metrics = eval_semantic(model, dl_val, device)
        print(f"[Warmup {epoch+1}/{EPOCHS_WARMUP}] loss={loss:.4f}  val_dice={val_metrics['dice']:.4f}  val_iou={val_metrics['iou']:.4f}")

    # Phase B: unfreeze backbone
    print("\n=== Phase B: Fine-tune (backbone unfrozen) ===")
    for p in model.encoder.parameters():
        p.requires_grad = True

    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": LR_HEAD},
            {"params": model.encoder.parameters(), "lr": LR_BACKBONE},
        ],
        weight_decay=WEIGHT_DECAY
    )

    for epoch in range(EPOCHS_FINETUNE):
        loss = train_one_epoch(model, dl_train, optimizer, device)
        val_metrics = eval_semantic(model, dl_val, device)
        print(f"[Finetune {epoch+1}/{EPOCHS_FINETUNE}] loss={loss:.4f}  val_dice={val_metrics['dice']:.4f}  val_iou={val_metrics['iou']:.4f}")

    ckpt_path = OUT_DIR / "dinov2_seg_multitask.pt"
    torch.save({"model": model.state_dict()}, ckpt_path)
    print("Saved:", ckpt_path)

    # COCO GT export for val split (fixed canvas)
    print("\n=== Build COCO GT for val split ===")
    coco_gt_path = OUT_DIR / "coco" / "val_gt.json"

    def gt_extract_instances_from_mask_path(msk_path: Path):
        mask_rgb = read_mask_rgb(msk_path)
        bin_mask = rgb_mask_to_binary(mask_rgb).astype(np.uint8)
        bin_mask_sq = resize_mask_to_square(bin_mask, INPUT_SIZE)
        insts = connected_components_instances(
            bin_mask_sq,
            min_area=MIN_AREA,
            max_area=MAX_AREA,
            keep_edge_objects=KEEP_EDGE_OBJECTS,
            mark_large_as_crowd=MARK_LARGE_AS_CROWD,
            scores_map=None
        )
        return insts

    file_to_image_id = build_coco_gt_json(
        pairs=val_split,
        out_json_path=coco_gt_path,
        image_id_start=1,
        ann_id_start=1,
        extract_instances_fn=gt_extract_instances_from_mask_path,
        category_name="cell",
        fixed_hw=(INPUT_SIZE, INPUT_SIZE),
    )
    print("COCO GT:", coco_gt_path)

    # COCOeval (val)
    print("\n=== COCOeval (val) ===")
    dl_val_for_pred = DataLoader(ds_val, batch_size=1, shuffle=False, num_workers=NUM_WORKERS)
    dt_results = predict_instances_for_coco(model, dl_val_for_pred, device, file_to_image_id=file_to_image_id)

    import json
    dt_path = OUT_DIR / "coco" / "val_dt.json"
    dt_path.parent.mkdir(parents=True, exist_ok=True)
    dt_path.write_text(json.dumps(dt_results, indent=2))
    print("Saved DT results:", dt_path)

    ap = coco_eval_segm(coco_gt_path, dt_results)
    print("COCO AP summary:", ap)

    sem = eval_semantic(model, dl_val, device)
    print(f"\n=== Final metrics (val) ===")
    print(f"Semantic union Dice={sem['dice']:.4f}, IoU={sem['iou']:.4f} | COCO AP={ap['AP']:.4f}, AP50={ap['AP50']:.4f}")


if __name__ == "__main__":
    main()
