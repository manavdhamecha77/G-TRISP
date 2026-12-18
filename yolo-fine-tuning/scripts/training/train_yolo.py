"""
train_yolo.py
========
Fine-tune a BMD-45 pretrained YOLOv12 model (S or X) on the 7-class custom
traffic dataset. The Ultralytics API automatically rebuilds the detection
head to match `nc` in the dataset yaml while transferring all backbone/neck
weights whose shapes match.

Usage
-----
# Quick 1-epoch sanity check (edit epochs in the yaml, or override on CLI)
python scripts/training/train_yolo.py \\
    --model weights/yolov12s_bmd45.pt \\
    --config configs/train_yolov12_s.yaml \\
    --epochs 1

# Full HPC run
python scripts/training/train_yolo.py \\
    --model weights/yolov12x_bmd45.pt \\
    --config configs/train_yolov12_x.yaml \\
    --epochs 100

# Resume an interrupted run
python scripts/training/train_yolo.py \\
    --model runs/train/yolov12s_traffic/weights/last.pt \\
    --config configs/train_yolov12_s.yaml \\
    --resume
"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_utils import load_model_with_new_head, load_yaml, set_seed, setup_logger

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune YOLOv12 (S/X) on the custom traffic dataset.")
    p.add_argument("--model", type=Path, required=True, help="Path to pretrained .pt weights (or a checkpoint to resume from)")
    p.add_argument("--config", type=Path, required=True, help="Path to training config yaml (configs/train_yolov12_s.yaml or train_yolov12_x.yaml)")

    # CLI overrides for the most commonly changed knobs; anything not passed
    # falls back to the value in --config.
    p.add_argument("--epochs", type=int, default=None, help="Override epochs from config (e.g. 1 for sanity check)")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--img-size", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--project", type=str, default=None)
    p.add_argument("--name", type=str, default=None)
    p.add_argument("--resume", action="store_true", help="Resume training from --model (should point at last.pt)")
    return p.parse_args()


def merge_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    overrides = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "img_size": args.img_size,
        "device": args.device,
        "workers": args.workers,
        "seed": args.seed,
        "project": args.project,
        "name": args.name,
    }
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value
    return cfg


def build_train_kwargs(cfg: Dict[str, Any], data_yaml: Path, resume: bool) -> Dict[str, Any]:
    """Translate our config yaml keys into Ultralytics YOLO.train() kwargs."""
    # Ultralytics expects a path to the dataset yaml, not a dict.
    # Convert to absolute path so it works from any directory.
    return dict(
        data=str(data_yaml.resolve()),
        epochs=cfg["epochs"],
        batch=cfg["batch_size"],
        imgsz=cfg["img_size"],
        optimizer=cfg.get("optimizer", "SGD"),
        lr0=cfg.get("lr0", 0.01),
        lrf=cfg.get("lrf", 0.01),
        momentum=cfg.get("momentum", 0.937),
        weight_decay=cfg.get("weight_decay", 0.0005),
        warmup_epochs=cfg.get("warmup_epochs", 3.0),
        warmup_momentum=cfg.get("warmup_momentum", 0.8),
        warmup_bias_lr=cfg.get("warmup_bias_lr", 0.1),
        cos_lr=cfg.get("cos_lr", True),
        patience=cfg.get("patience", 20),
        workers=cfg.get("workers", 8),
        amp=cfg.get("amp", True),
        device=cfg.get("device", 0),
        seed=cfg.get("seed", 42),
        deterministic=cfg.get("deterministic", True),
        save_period=cfg.get("save_period", -1),
        project=cfg.get("project", "runs/train"),
        name=cfg.get("name", "exp"),
        exist_ok=cfg.get("exist_ok", False),
        freeze=cfg.get("freeze", 0) or None,
        resume=resume,
        plots=True,        # produces results.png, confusion_matrix.png, PR/P/R/F1 curves, labels.jpg, etc.
        save=True,          # ensures best.pt / last.pt are written
        verbose=True,
    )


def main() -> None:
    args = parse_args()
    logger = setup_logger("train")

    cfg = load_yaml(args.config)
    cfg = merge_overrides(cfg, args)

    seed = cfg.get("seed", 42)
    set_seed(seed)
    logger.info(f"Random seed set to {seed} for reproducibility.")

    data_yaml_template = PROJECT_ROOT / cfg.get("data", "configs/traffic_dataset.yaml")
    if not data_yaml_template.exists():
        raise FileNotFoundError(f"Dataset yaml template not found: {data_yaml_template}")

    dataset_cfg = load_yaml(data_yaml_template)
    num_classes = dataset_cfg.get("nc", 7)
    logger.info(f"Dataset template '{data_yaml_template}' declares nc={num_classes} classes: {dataset_cfg.get('names')}")

    # Convert all paths to absolute so Ultralytics finds them from any working directory
    # (Windows local machine, HPC node, different subdirectory, etc.)
    dataset_root = data_yaml_template.parent / dataset_cfg.get("path", ".")
    dataset_cfg["path"] = str(dataset_root.resolve())
    for key in ["train", "val", "test"]:
        if key in dataset_cfg:
            dataset_cfg[key] = str((dataset_root / dataset_cfg[key]).resolve())
    
    logger.info("Dataset paths (resolved to absolute):")
    logger.info(f"    path: {dataset_cfg['path']}")
    logger.info(f"    train: {dataset_cfg['train']}")
    logger.info(f"    val: {dataset_cfg['val']}")
    logger.info(f"    test: {dataset_cfg['test']}")

    # Write a temporary dataset yaml with absolute paths so Ultralytics uses it
    data_yaml_absolute = PROJECT_ROOT / ".dataset_abs.yaml"
    from utils import save_yaml
    save_yaml(dataset_cfg, data_yaml_absolute)
    logger.info(f"Temporary dataset yaml with absolute paths written to: {data_yaml_absolute}")

    logger.info(f"Loading model: {args.model}")
    model = load_model_with_new_head(args.model, num_classes=num_classes, logger=logger)

    train_kwargs = build_train_kwargs(cfg, data_yaml_absolute, resume=args.resume)

    logger.info("Starting training with the following configuration:")
    for k, v in train_kwargs.items():
        logger.info(f"    {k}: {v}")

    results = model.train(**train_kwargs)

    logger.info("Training finished.")
    save_dir = getattr(results, "save_dir", None)
    if save_dir:
        logger.info(f"Artifacts (best.pt, last.pt, results.csv, results.png, curves, ...) saved to: {save_dir}")
    logger.info(
        "To increase training length on next run, edit `epochs` in "
        f"{args.config} (or pass --epochs N on CLI) — no other code changes are required."
    )


if __name__ == "__main__":
    main()