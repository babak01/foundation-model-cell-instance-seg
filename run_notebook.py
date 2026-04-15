#!/usr/bin/env python3
"""
run_notebook.py
Single-command, reproducible execution of the assignment notebook.

This script:
1) Performs pre-flight checks (dataset + checkpoint present).
2) Executes the notebook top-to-bottom (EVAL ONLY).
3) Writes an executed .ipynb and an .html report into ./outputs/.

Usage:
  python run_notebook.py
  python run_notebook.py --notebook Babak_V_Ghaffari_Merck_Cell_Instance_Segmentation.ipynb
  python run_notebook.py --timeout 7200
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
from nbconvert import HTMLExporter


def die(msg: str, code: int = 2) -> None:
    print(f"\n[ERROR] {msg}\n", file=sys.stderr)
    sys.exit(code)


def preflight(repo_root: Path, input_notebook: Path) -> None:
    if not input_notebook.exists():
        die(f"Notebook not found: {input_notebook}")

    # Dataset structure expected by the notebook
    bccd = repo_root / "BCCD"
    expected = [
        bccd / "train" / "original",
        bccd / "train" / "mask",
        bccd / "test" / "original",
        bccd / "test" / "mask",
    ]
    missing = [p for p in expected if not p.exists()]
    if missing:
        die(
            "BCCD dataset folders are missing.\n\n"
            "NOTE: The dataset is intentionally not included in the submission ZIP "
            "(Kaggle terms / file size constraints).\n\n"
            "Expected folder structure under the repository root:\n"
            "  ./BCCD/train/original\n"
            "  ./BCCD/train/mask\n"
            "  ./BCCD/test/original\n"
            "  ./BCCD/test/mask\n\n"
            "How to fix:\n"
            "  1) Download the dataset from Kaggle:\n"
            "     https://www.kaggle.com/datasets/jeetblahiri/bccd-dataset-with-mask/data\n"
            "  2) Unzip it\n"
            "  3) Place/rename the extracted folder as:  ./BCCD\n"
            "  4) Re-run:  python run_notebook.py\n"
        )

    # Checkpoint used by the notebook (evaluation-only)
    ckpt = repo_root / "outputs" / "dinov2_seg_multitask.pt"
    if not ckpt.exists():
        die(
            "Checkpoint not found: outputs/dinov2_seg_multitask.pt\n\n"
            "This submission is evaluation-only and does not train.\n"
            "Please ensure the checkpoint exists under:\n"
            "  ./outputs/dinov2_seg_multitask.pt\n"
        )


def main() -> int:
    # Force eval-only unless user explicitly overrides
    os.environ.setdefault("EVAL_ONLY", "1")

    # Windows: reduce pyzmq/asyncio Proactor warnings in some environments
    if sys.platform.startswith("win"):
        try:
            import asyncio  # noqa
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())  # type: ignore[attr-defined]
        except Exception:
            pass

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--notebook",
        type=str,
        default="Babak_V_Ghaffari_Merck_Cell_Instance_Segmentation.ipynb",
        help="Input notebook path (relative to repo root).",
    )
    ap.add_argument(
        "--out-ipynb",
        type=str,
        default="outputs/executed_notebook.ipynb",
        help="Executed notebook output path.",
    )
    ap.add_argument(
        "--out-html",
        type=str,
        default="outputs/executed_report.html",
        help="HTML report output path.",
    )
    ap.add_argument(
        "--timeout",
        type=int,
        default=7200,
        help="Per-cell execution timeout in seconds.",
    )
    ap.add_argument(
        "--iopub-timeout",
        type=int,
        default=1800,
        help="IOPub timeout in seconds (prevents indefinite hangs).",
    )
    ap.add_argument(
        "--kernel",
        type=str,
        default="python3",
        help="Jupyter kernel name to use for execution.",
    )
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent
    nb_path = (repo_root / args.notebook).resolve()
    out_ipynb = (repo_root / args.out_ipynb).resolve()
    out_html = (repo_root / args.out_html).resolve()

    preflight(repo_root, nb_path)

    out_ipynb.parent.mkdir(parents=True, exist_ok=True)
    out_html.parent.mkdir(parents=True, exist_ok=True)

    print("[INFO] EVAL_ONLY =", os.environ.get("EVAL_ONLY"))
    print("[INFO] Loading notebook:", nb_path)
    nb = nbformat.read(nb_path, as_version=4)

    print("[INFO] Executing notebook (first run may download DINOv2 weights)...")
    ep = ExecutePreprocessor(
        timeout=args.timeout,
        kernel_name=args.kernel,
        iopub_timeout=args.iopub_timeout,
        allow_errors=False,
    )
    ep.preprocess(nb, {"metadata": {"path": str(repo_root)}})

    print("[INFO] Writing executed notebook:", out_ipynb)
    nbformat.write(nb, out_ipynb)

    print("[INFO] Exporting HTML report:", out_html)
    html_exporter = HTMLExporter()
    body, _resources = html_exporter.from_notebook_node(nb)
    out_html.write_text(body, encoding="utf-8")

    print("\n[OK] Done.")
    print(" - Executed notebook:", out_ipynb)
    print(" - HTML report     :", out_html)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
