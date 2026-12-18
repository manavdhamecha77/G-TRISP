"""
split_dataset.py
=================
Splits a flat YOLO-format dataset:

    dataset/
        images/
        labels/

into

    dataset/train/{images,labels}
    dataset/val/{images,labels}
    dataset/test/{images,labels}

using an 80/10/10 split (configurable), preserving image-label pairs.

Usage
-----
python scripts/dataset/split_dataset.py --source dataset_raw --output dataset --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 --seed 42
"""

from __future__ import annotations

import sys
import argparse
import shutil
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_utils import set_seed, setup_logger

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

logger = setup_logger("split_dataset")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Split a YOLO dataset into train/val/test.")
    p.add_argument("--source", type=Path, required=True, help="Path to source dataset (contains images/ and labels/)")
    p.add_argument("--output", type=Path, required=True, help="Output dataset root (will contain train/val/test)")
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--test-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--copy", action="store_true", default=True, help="Copy files (default). Use --move to move instead.")
    p.add_argument("--move", dest="copy", action="store_false", help="Move files instead of copying them.")
    return p.parse_args()


def find_image_label_pairs(source: Path) -> List[Tuple[Path, Path]]:
    """Return list of (image_path, label_path) pairs found under source/images and source/labels."""
    images_dir = source / "images"
    labels_dir = source / "labels"

    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(f"Expected {images_dir} and {labels_dir} to exist.")

    pairs: List[Tuple[Path, Path]] = []
    missing_labels: List[str] = []

    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label_path = labels_dir / f"{img_path.stem}.txt"
        if label_path.exists():
            pairs.append((img_path, label_path))
        else:
            missing_labels.append(img_path.name)

    if missing_labels:
        logger.warning(f"{len(missing_labels)} images have NO matching label file and will be skipped:")
        for name in missing_labels[:20]:
            logger.warning(f"  missing label for: {name}")
        if len(missing_labels) > 20:
            logger.warning(f"  ... and {len(missing_labels) - 20} more")

    return pairs


def split_pairs(
    pairs: List[Tuple[Path, Path]], train_ratio: float, val_ratio: float, test_ratio: float, seed: int
) -> Tuple[List[Tuple[Path, Path]], List[Tuple[Path, Path]], List[Tuple[Path, Path]]]:
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"train/val/test ratios must sum to 1.0, got {total_ratio}")

    set_seed(seed)
    import random

    shuffled = pairs[:]
    random.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    # test gets the remainder to avoid rounding-induced dropped samples
    n_test = n - n_train - n_val

    train_pairs = shuffled[:n_train]
    val_pairs = shuffled[n_train : n_train + n_val]
    test_pairs = shuffled[n_train + n_val :]

    assert len(train_pairs) + len(val_pairs) + len(test_pairs) == n
    return train_pairs, val_pairs, test_pairs


def materialize_split(pairs: List[Tuple[Path, Path]], out_dir: Path, copy: bool) -> None:
    images_out = out_dir / "images"
    labels_out = out_dir / "labels"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    op = shutil.copy2 if copy else shutil.move

    for img_path, label_path in pairs:
        op(str(img_path), str(images_out / img_path.name))
        op(str(label_path), str(labels_out / label_path.name))


def main() -> None:
    args = parse_args()

    logger.info(f"Scanning source dataset: {args.source}")
    pairs = find_image_label_pairs(args.source)
    logger.info(f"Found {len(pairs)} valid image-label pairs.")

    if len(pairs) == 0:
        logger.error("No valid image-label pairs found. Aborting.")
        return

    train_pairs, val_pairs, test_pairs = split_pairs(
        pairs, args.train_ratio, args.val_ratio, args.test_ratio, args.seed
    )

    logger.info(f"Split sizes -> train: {len(train_pairs)}, val: {len(val_pairs)}, test: {len(test_pairs)}")

    action = "Copying" if args.copy else "Moving"
    logger.info(f"{action} files into {args.output} ...")

    materialize_split(train_pairs, args.output / "train", args.copy)
    materialize_split(val_pairs, args.output / "val", args.copy)
    materialize_split(test_pairs, args.output / "test", args.copy)

    logger.info("Dataset split complete.")
    logger.info(f"  train: {args.output / 'train'}")
    logger.info(f"  val:   {args.output / 'val'}")
    logger.info(f"  test:  {args.output / 'test'}")


if __name__ == "__main__":
    main()
