"""
yolo_utils.py
========
Shared utilities used across the traffic_yolov12 pipeline:
    - logging setup
    - reproducible seeding
    - BMD-45 -> 7-class semantic mapping
    - YAML config loading
    - detection-head replacement helper
    - lightweight timing / GPU-memory helpers

All other scripts (train_yolo.py, evaluate_checkpoint.py, benchmark_checkpoints.py, predict_video.py,
split_dataset.py, verify_dataset.py) import from this module so behaviour
stays consistent across the whole pipeline.
"""

from __future__ import annotations

import logging
import os
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import numpy as np
import yaml

# --------------------------------------------------------------------------- #
# Class definitions
# --------------------------------------------------------------------------- #

# Final 7-class taxonomy used by the fine-tuned model / custom dataset.
TARGET_CLASSES: List[str] = [
    "Car",
    "HCV",
    "Bus",
    "Three-wheeler",
    "Two-wheeler",
    "LCV",
    "Pedestrian",
]
NUM_TARGET_CLASSES = len(TARGET_CLASSES)

# Original BMD-45 taxonomy (13 classes) that the pretrained backbone/neck were
# trained on. NOTE: this is the set relevant to this project's re-mapping;
# the full BMD-45 benchmark contains more classes overall, but these are the
# ones semantically related to the 7 target classes below.
BMD45_SOURCE_CLASSES: List[str] = [
    "Hatchback",
    "Sedan",
    "SUV",
    "MUV",
    "Van",
    "Truck",
    "TempoTraveller",
    "Bus",
    "MiniBus",
    "Three-wheeler",
    "Two-wheeler",
    "Bicycle",
    "LCV",
]

# Semantic mapping: BMD-45 class name -> target (7-class) class name.
# "Pedestrian" has no BMD-45 source; it is a new class the fine-tuned head
# must learn from scratch.
BMD45_TO_TARGET: Dict[str, str] = {
    "Hatchback": "Car",
    "Sedan": "Car",
    "SUV": "Car",
    "MUV": "Car",
    "Van": "Car",
    "Truck": "HCV",
    "TempoTraveller": "HCV",
    "Bus": "Bus",
    "MiniBus": "Bus",
    "Three-wheeler": "Three-wheeler",
    "Two-wheeler": "Two-wheeler",
    "Bicycle": "Two-wheeler",
    "LCV": "LCV",
}

# Convenience: index (in BMD45_SOURCE_CLASSES order) -> index in TARGET_CLASSES.
# Used by benchmark_checkpoints.py to fairly compare the *original* 13-class pretrained
# model's predictions against the fine-tuned 7-class model, by collapsing
# the original model's fine-grained predictions into the coarser target
# taxonomy before computing metrics.
def build_source_to_target_index_map(
    source_classes: List[str] = BMD45_SOURCE_CLASSES,
    target_classes: List[str] = TARGET_CLASSES,
    mapping: Dict[str, str] = BMD45_TO_TARGET,
) -> Dict[int, int]:
    target_index = {name: i for i, name in enumerate(target_classes)}
    out: Dict[int, int] = {}
    for i, src_name in enumerate(source_classes):
        tgt_name = mapping.get(src_name)
        if tgt_name is not None:
            out[i] = target_index[tgt_name]
    return out


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #

def setup_logger(name: str, log_file: Optional[Path] = None, level: int = logging.INFO) -> logging.Logger:
    """Create a logger that writes to stdout and, optionally, to a file."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        # Avoid duplicate handlers if setup_logger is called more than once.
        return logger

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #

def set_seed(seed: int = 42) -> None:
    """Seed python, numpy and torch (if available) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Deterministic algorithms where possible. Some ops do not have a
        # deterministic implementation; warn_only avoids hard failures.
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# --------------------------------------------------------------------------- #
# Config loading
# --------------------------------------------------------------------------- #

def load_yaml(path: Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    return data or {}


def save_yaml(data: Dict[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)


# --------------------------------------------------------------------------- #
# Model head replacement
# --------------------------------------------------------------------------- #

def load_model_with_new_head(weights_path: Path, num_classes: int, logger: Optional[logging.Logger] = None):
    """
    Load a BMD-45 pretrained YOLOv12 checkpoint and reconfigure the detection
    head for `num_classes` output classes, while keeping the pretrained
    backbone and neck weights intact.

    Ultralytics handles this natively: instantiating YOLO(weights) then
    calling .train(..., data=<yaml with nc=num_classes>, ...) will
    automatically rebuild the final detection layer to match `nc` in the
    dataset yaml, transferring all backbone/neck weights whose shapes match
    and randomly initializing only the new head layers. This function makes
    that behaviour explicit and logs what is happening.
    """
    from ultralytics import YOLO

    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"Pretrained weights not found: {weights_path}")

    model = YOLO(str(weights_path))

    if logger:
        logger.info(f"Loaded pretrained checkpoint: {weights_path}")
        logger.info(
            "Detection head will be automatically rebuilt for "
            f"{num_classes} classes when training starts (backbone/neck weights are preserved)."
        )
    return model


# --------------------------------------------------------------------------- #
# Timing / hardware helpers
# --------------------------------------------------------------------------- #

@contextmanager
def timer() -> Iterator[Dict[str, float]]:
    """Context manager that records elapsed wall-clock time in seconds."""
    result: Dict[str, float] = {}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["elapsed"] = time.perf_counter() - start


def get_gpu_memory_mb() -> Optional[float]:
    """Return current peak GPU memory allocated (MB), or None if no GPU/torch."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    except ImportError:
        return None


def count_parameters(model) -> int:
    """Count total trainable+non-trainable parameters of a torch/ultralytics model."""
    try:
        # Ultralytics YOLO wrapper exposes .model (a torch.nn.Module)
        torch_model = getattr(model, "model", model)
        return sum(p.numel() for p in torch_model.parameters())
    except Exception:
        return -1


def get_gflops(model) -> Optional[float]:
    """Best-effort GFLOPs retrieval from an Ultralytics YOLO model."""
    try:
        info = model.info(verbose=False)
        # Ultralytics model.info() returns (n_layers, n_params, n_gradients, gflops)
        if isinstance(info, (list, tuple)) and len(info) >= 4:
            return float(info[3])
    except Exception:
        pass
    return None
