# Merck Coding Assignment — Cell Instance Segmentation with a Foundation-Model Backbone (DINOv2)

**Candidate:** Babak V‑Ghaffari, Ph.D.  
**Goal:** Demonstrate how a computational pathology foundation model (**UNI or similar backbone**) can be repurposed for **fine‑grained cell instance segmentation** using the **BCCD dataset**.

> **Important note on UNI access:** I attempted to obtain access to the **UNI** model/weights (via Mahmood’s access/distribution process), but I did not receive access in time to use UNI in this submission. To remain aligned with the instruction “UNI **or similar backbone**” *and* keep the work fully reproducible, I used **DINOv2 ViT‑S/14** as a public, foundation‑model backbone with the same adaptation pattern (foundation encoder → task‑specific decoder/heads).

---

## Instructions & materials (from assignment)

- Paper: **Towards a general-purpose foundation model for computational pathology** (Nature Medicine, 2024)  
  https://www.nature.com/articles/s41591-024-02857-3
- Data: **BCCD dataset with masks**  
  https://www.kaggle.com/datasets/jeetblahiri/bccd-dataset-with-mask/data
- Deliverables:
  1) **Code**: Jupyter Notebook (`.ipynb`) with clear reproducible instructions  
  2) **Documentation**: `README.md` explaining design, training, metrics (IoU/Dice/mAP), qualitative examples (successes + failures), and reflections

---

## 1) What’s in the submission folder

```
submission/
  Babak_V_Ghaffari_Merck_Cell_Instance_Segmentation.ipynb   # single entry point (evaluation)
  README.md
  requirements.txt
  environment.yml
  run.bat                      # one-command run (Windows)
  run.sh                       # one-command run (Linux/macOS)
  run_notebook.py              # headless notebook executor → executed .ipynb + HTML report
  src/                         # helper modules (data, instances, COCO eval, configs)
  outputs/                     # lightweight results (figures + JSON metrics + checkpoint)
  BCCD/                        # NOT included (download separately from Kaggle)
```

### Why `run.bat` and `run.sh` (instead of only an `.ipynb`)?
A plain notebook requires reviewers to:
- create an environment manually,
- install dependencies,
- open Jupyter,
- run cells in the right order,
- and manage output artifacts.

The provided runners make review predictable:
- **One command** sets up a local venv, installs deps, runs the notebook top‑to‑bottom via `nbconvert`.
- It automatically produces:
  - `outputs/executed_notebook.ipynb`
  - `outputs/executed_report.html`

This reduces environment friction and improves reproducibility.

---

## 2) Platform testing note

- ✅ Tested on **Windows 11** using `run.bat`.
- ⚠️ `run.sh` is provided for Linux/macOS compatibility, but I did not have access to macOS to test it end‑to‑end.

---

## 3) Dataset

**Dataset:** BCCD dataset with masks (Kaggle)  
https://www.kaggle.com/datasets/jeetblahiri/bccd-dataset-with-mask/data

### Dataset is intentionally not included
The submission ZIP does **not** contain the dataset due to Kaggle terms and ZIP size constraints.

### Expected folder layout (place next to the notebook)
```
BCCD/
  train/
    original/   (*.png)
    mask/       (*.png)
  test/
    original/   (*.png)
    mask/       (*.png)
```

### Pairing and split strategy
- Images/masks are paired by **filename stem** (orphans ignored).
- Train split is shuffled with a fixed seed; **15%** is held out for validation.
- Test split uses `BCCD/test/*`.

**Split sizes for the reported run:**
- Train: **904**
- Val: **159**
- Test: **146**

---

## 4) Preprocessing & augmentations

### Canvas normalization (critical for COCO evaluation)
All samples are resized (aspect‑preserving) so `max(H, W) → INPUT_SIZE`, then padded to a fixed `(INPUT_SIZE, INPUT_SIZE)` canvas.

**COCOeval requirement:** GT instances are extracted **after** resizing/padding masks to the same canvas used for predictions; otherwise GT/DT mask size mismatch can invalidate COCO metrics.

### Augmentation (train only)
- Random H/V flips
- Small rotations (±15°)
- Mild brightness/contrast perturbation

**Histopathology relevance (what I’d add for real H&E/WSI):**
- Stain normalization (Macenko/Reinhard) + stain-aware augmentation
- Patch extraction from WSI tiles, multi-scale sampling

---

## 5) Model adaptation and design choices (foundation backbone → instance segmentation)

### Why DINOv2 is a reasonable “UNI-like” proxy here
UNI is a pathology‑specific foundation encoder; DINOv2 is a public, general foundation encoder. For this assignment, the key demonstration is the **adaptation strategy**, which is backbone‑agnostic:
- use pretrained token representations,
- decode to dense maps,
- add auxiliary supervision to separate touching objects,
- convert semantic outputs to instances.

### Architecture
**Backbone:** DINOv2 ViT‑S/14 (patch token embedding dim ≈ 384)  
**Decoder:** convolutional upsampling (“StrongDecoder”)  
**Heads (multi-task):**
1. Foreground (cell vs background)
2. Boundary prediction (separate touching cells)
3. Distance-to-center (watershed seeding)

### Instance extraction (post-processing)
1. Boundary suppression: `p_adj = p_fg * (1 - α * p_boundary)`  
2. Threshold + morphology cleanup  
3. Seeds from distance map (or EDT fallback)  
4. Watershed to split instances  
5. Area filtering

This is a common biomedical pattern when instance labels are not directly provided.

---

## 6) Training procedure and hyperparameters (used to create the included checkpoint)

Training was performed in two phases:
1. **Warmup**: freeze backbone, train decoder/heads
2. **Fine-tune**: unfreeze backbone with smaller LR

**Hyperparameters used for the reported checkpoint:**
- INPUT_SIZE: **1120**
- BATCH_SIZE: **1**
- Warmup epochs: **1**
- Fine‑tune epochs: **3**
- LR (head): **3e‑4**
- LR (backbone): **1e‑5**
- Weight decay: **1e‑4**

### Loss functions
`L = L_seg + λ_boundary * L_boundary + λ_distance * L_distance`

- Seg: `0.5*BCEWithLogits + 0.5*Dice`
- Boundary: `0.5*BCEWithLogits(pos_weight) + 0.5*Dice`
- Distance: SmoothL1 regression

Rationale: Dice targets overlap, BCE stabilizes training; boundary is sparse so it needs weighting; distance supervision improves watershed seed stability.

---

## 7) Quantitative results (Validation)

### Semantic (union mask) metrics
| Metric | Value |
|---|---:|
| Dice (semantic union) | **0.9528** |
| IoU (semantic union) | **0.9106** |

### Instance segmentation (COCO segm) metrics
| Metric | Value |
|---|---:|
| mAP (AP@[0.50:0.95]) | **0.3944** |
| AP50 | **0.5962** |
| AP75 | **0.4516** |
| APsmall | **0.0000** |
| APmedium | **0.4103** |
| APlarge | **0.0128** |

### Metric trade‑offs (IoU/Dice vs mAP)
- Dice/IoU can be high because they measure **foreground overlap**.
- mAP is lower because it penalizes **instance-level errors**:
  - merged touching cells (FN / low matches),
  - over-splitting (FP),
  - stricter localization at AP75.

---

## 8) Qualitative visualizations (successes + failure cases)

Artifacts are saved under:
- `outputs/viz_val/` — semantic overlays + boundary/dist panels
- `outputs/viz_instance/` — instance edge overlays + TP/FP/FN summaries

### Included examples (paths)
**Semantic overlays (GT=green, Pred=red):**
- `outputs/viz_val/pred_00.png`
- `outputs/viz_val/pred_01.png`

**Instance evaluation (GT edges=green, Pred edges=red):**
- `outputs/viz_instance/inst_eval_00.png`
- `outputs/viz_instance/inst_eval_03.png`
- `outputs/viz_instance/inst_eval_07.png`

If you view this README in a renderer that supports relative images:

![Semantic overlay 00](outputs/viz_val/pred_00.png)
![Semantic overlay 01](outputs/viz_val/pred_01.png)
![Instance eval 00](outputs/viz_instance/inst_eval_00.png)
![Instance eval 03](outputs/viz_instance/inst_eval_03.png)
![Instance eval 07](outputs/viz_instance/inst_eval_07.png)

**Typical failure mode (what to look for):**
- Dense clusters where boundaries are faint → watershed may merge cells → recall/mAP decreases.

---

## 9) How to run (reproducible)

### Step 1 — Download dataset (required)
Download and unzip the Kaggle dataset, then place it as `./BCCD` next to the notebook:
https://www.kaggle.com/datasets/jeetblahiri/bccd-dataset-with-mask/data

### Step 2 — One-command run (recommended)
**Windows (tested):**
```bat
run.bat
```

**Linux/macOS (provided; not tested on macOS):**
```bash
bash run.sh
```

The runner will:
1) preflight-check the dataset folders  
2) create `.venv/`  
3) install dependencies (`requirements.txt`)  
4) execute the notebook headlessly (`run_notebook.py`)  
5) write:
- `outputs/executed_notebook.ipynb`
- `outputs/executed_report.html`

### Notes
- On first run, the backbone weights may download via `torch.hub` (if not already cached).
- This submission is configured to **run evaluation using the included checkpoint** (`outputs/dinov2_seg_multitask.pt`) and is not intended to retrain during reviewer runs.

---

## 10) Reflections, challenges, and potential improvements

**Challenges**
- Instance separation is the hardest part: merged clusters and boundary ambiguity reduce mAP even when Dice/IoU are high.
- BCCD provides binary masks, so instances must be inferred via connected components + separation.

**Improvements**
- Replace watershed with a learned instance head (Mask2Former/CondInst/DETR-style)
- Multi-scale decoder / FPN for small objects
- Better seeding and adaptive thresholds
- For real computational pathology: stain normalization + patch-based training on WSI

---

## Contact
Babak V‑Ghaffari, Ph.D.
