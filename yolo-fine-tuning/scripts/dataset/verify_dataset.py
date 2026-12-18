"""
verify_dataset.py
==================
Sanity-checks a YOLO-format dataset split (or a whole dataset root containing
train/val/test) for common issues before training:

    * every image has a matching label file
    * every label file has a matching image
    * every class id is within [0, num_classes)
    * bounding boxes are normalized (0-1) and well-formed (cx, cy, w, h)
    * no corrupted / unparsable label lines
    * duplicate lines within a label file (warning)
    * empty / missing label files (warning)

Usage
-----
python scripts/dataset/verify_dataset.py --root dataset --num-classes 7
python scripts/dataset/verify_dataset.py --split dataset/train --num-classes 7
"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_utils import setup_logger

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

logger = setup_logger("verify_dataset")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify a YOLO-format dataset for common issues.")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--root", type=Path, help="Dataset root containing train/val/test subfolders")
    g.add_argument("--split", type=Path, help="Single split folder containing images/ and labels/")
    p.add_argument("--num-classes", type=int, required=True, help="Number of valid classes (ids 0..num_classes-1)")
    return p.parse_args()


def verify_split(split_dir: Path, num_classes: int) -> bool:
    """Verify a single split (folder with images/ and labels/). Returns True if OK (no hard errors)."""
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"

    ok = True

    if not images_dir.exists() or not labels_dir.exists():
        logger.error(f"[{split_dir}] Missing images/ or labels/ subdirectory.")
        return False

    image_files = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS])
    label_files = sorted(labels_dir.glob("*.txt"))

    image_stems = {p.stem for p in image_files}
    label_stems = {p.stem for p in label_files}

    missing_labels = image_stems - label_stems
    orphan_labels = label_stems - image_stems

    if missing_labels:
        logger.warning(f"[{split_dir.name}] {len(missing_labels)} images have NO matching label file:")
        for name in sorted(missing_labels)[:20]:
            logger.warning(f"    missing label: {name}")

    if orphan_labels:
        logger.warning(f"[{split_dir.name}] {len(orphan_labels)} label files have NO matching image:")
        for name in sorted(orphan_labels)[:20]:
            logger.warning(f"    orphan label: {name}")

    n_empty = 0
    n_corrupted = 0
    n_invalid_class = 0
    n_unnormalized = 0
    n_duplicates = 0

    for label_path in label_files:
        try:
            lines = label_path.read_text().strip().splitlines()
        except Exception as e:
            logger.error(f"[{split_dir.name}] Could not read {label_path.name}: {e}")
            n_corrupted += 1
            ok = False
            continue

        if len(lines) == 0:
            n_empty += 1
            logger.warning(f"[{split_dir.name}] Empty label file: {label_path.name}")
            continue

        seen_lines = set()
        for line_no, line in enumerate(lines, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            if stripped in seen_lines:
                n_duplicates += 1
                logger.warning(
                    f"[{split_dir.name}] Duplicate annotation line in {label_path.name} (line {line_no})"
                )
            seen_lines.add(stripped)

            parts = stripped.split()
            if len(parts) != 5:
                logger.error(
                    f"[{split_dir.name}] Corrupted label line in {label_path.name} (line {line_no}): "
                    f"expected 5 fields, got {len(parts)} -> '{stripped}'"
                )
                n_corrupted += 1
                ok = False
                continue

            try:
                cls_id = int(parts[0])
                cx, cy, w, h = (float(x) for x in parts[1:])
            except ValueError:
                logger.error(
                    f"[{split_dir.name}] Non-numeric value in {label_path.name} (line {line_no}): '{stripped}'"
                )
                n_corrupted += 1
                ok = False
                continue

            if not (0 <= cls_id < num_classes):
                logger.error(
                    f"[{split_dir.name}] Invalid class id {cls_id} in {label_path.name} "
                    f"(line {line_no}); valid range is 0..{num_classes - 1}"
                )
                n_invalid_class += 1
                ok = False

            values = [cx, cy, w, h]
            if any(v < 0.0 or v > 1.0 for v in values) or w <= 0 or h <= 0:
                logger.error(
                    f"[{split_dir.name}] Bounding box not normalized / invalid in {label_path.name} "
                    f"(line {line_no}): cx={cx}, cy={cy}, w={w}, h={h}"
                )
                n_unnormalized += 1
                ok = False

    logger.info(
        f"[{split_dir.name}] Summary -> images: {len(image_files)}, labels: {len(label_files)}, "
        f"missing_labels: {len(missing_labels)}, orphan_labels: {len(orphan_labels)}, "
        f"empty_labels: {n_empty}, corrupted_lines: {n_corrupted}, "
        f"invalid_class_ids: {n_invalid_class}, unnormalized_boxes: {n_unnormalized}, "
        f"duplicate_lines: {n_duplicates}"
    )

    return ok


def main() -> None:
    args = parse_args()

    if args.split is not None:
        splits = [args.split]
    else:
        splits = [args.root / s for s in ("train", "val", "test") if (args.root / s).exists()]
        if not splits:
            logger.error(f"No train/val/test subfolders found under {args.root}")
            return

    all_ok = True
    for split_dir in splits:
        logger.info(f"Verifying split: {split_dir}")
        split_ok = verify_split(split_dir, args.num_classes)
        all_ok = all_ok and split_ok

    if all_ok:
        logger.info("Dataset verification PASSED (no hard errors). Review warnings above if any.")
    else:
        logger.error("Dataset verification FAILED. Fix the errors above before training.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
