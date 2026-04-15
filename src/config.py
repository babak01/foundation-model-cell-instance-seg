# src/config.py
"""
Single source of truth for dataset decisions + training knobs.

IMPORTANT:
- Keep these consistent with your EDA notebook.
- Default MIN_AREA=100 and MAX_AREA=38540 match what you justified via visual inspection + p99.95.
"""

SEED = 42

# --- EDA decisions (from your notebook) ---
MIN_AREA = 300
MAX_AREA = 38540          # p99.95 (your computed value)
KEEP_EDGE_OBJECTS = True  # recommended for segmentation training
MARK_LARGE_AS_CROWD = True  # better than dropping: communicates ambiguity

# --- Training / inference knobs ---
INPUT_SIZE = 896          # multiple of 14 (DINOv2 vits14 patch size)
BATCH_SIZE = 2
NUM_WORKERS = 2

EPOCHS_WARMUP = 1         # freeze backbone, train head
EPOCHS_FINETUNE = 3       # unfreeze backbone (optional), smaller LR
LR_HEAD = 3e-4
LR_BACKBONE = 3e-5        # 10x smaller than head
WEIGHT_DECAY = 1e-4

# segmentation threshold for instance extraction (prediction → CC)
PRED_THRESHOLD = 0.5

# keep predictions small specks out
PRED_MIN_AREA = 50
PRED_MAX_AREA = None      # usually don't clamp predictions; set to MAX_AREA if needed

DEVICE = "cuda"           # "cuda" if available, else auto-fallback in script
