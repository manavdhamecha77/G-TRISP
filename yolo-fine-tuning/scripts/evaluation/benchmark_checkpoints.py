"""
benchmark_checkpoints.py
============
Compares the ORIGINAL BMD-45 pretrained checkpoint against a FINE-TUNED
checkpoint on your 7-class test dataset, producing a side-by-side table and
CSV of:

    Precision, Recall, AP50, AP75, AP50:95, F1, FPS, Latency, #Params

Important caveat handled automatically
---------------------------------------
The original BMD-45 checkpoint predicts its native 13-class taxonomy, while
your test set is labeled with the 7-class taxonomy. To make the comparison
fair, this script remaps the original model's predicted class ids into the
7-class target taxonomy using the semantic mapping defined in
scripts/yolo_utils.py (BMD45_TO_TARGET) before computing metrics. Classes with no
BMD-45 source (i.e. "Pedestrian") can never be predicted by the original
model, which is expected and reflects a genuine capability gap the fine-tuned
model is meant to close.

Usage
-----
python scripts/evaluation/benchmark_checkpoints.py \\
    --original weights/yolov12s_bmd45.pt \\
    --finetuned runs/train/yolov12s_traffic/weights/best.pt \\
    --data configs/traffic_dataset.yaml \\
    --split test \\
    --output runs/benchmark/yolov12s_comparison.csv
"""

from __future__ import annotations

import sys
import argparse
import csv
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_utils import (
    BMD45_SOURCE_CLASSES,
    build_source_to_target_index_map,
    count_parameters,
    get_gflops,
    load_yaml,
    setup_logger,
)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark original BMD-45 pretrained model vs fine-tuned model.")
    p.add_argument("--original", type=Path, required=True, help="Path to original BMD-45 pretrained .pt")
    p.add_argument("--finetuned", type=Path, required=True, help="Path to fine-tuned .pt (e.g. best.pt)")
    p.add_argument("--data", type=Path, default=Path("configs/traffic_dataset.yaml"))
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--img-size", type=int, default=640)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--speed-samples", type=int, default=100)
    p.add_argument("--output", type=Path, default=Path("runs/benchmark/comparison.csv"))
    return p.parse_args()


def remap_original_predictions_dir(raw_labels_dir: Path, remapped_labels_dir: Path, index_map: Dict[int, int]) -> None:
    """
    Rewrite a directory of YOLO-format prediction .txt files (13-class ids)
    into the 7-class target taxonomy using index_map, dropping predictions
    for source classes that have no target equivalent.
    """
    remapped_labels_dir.mkdir(parents=True, exist_ok=True)
    for label_file in raw_labels_dir.glob("*.txt"):
        out_lines = []
        for line in label_file.read_text().strip().splitlines():
            parts = line.split()
            if not parts:
                continue
            cls_id = int(float(parts[0]))
            if cls_id in index_map:
                new_id = index_map[cls_id]
                out_lines.append(" ".join([str(new_id)] + parts[1:]))
        (remapped_labels_dir / label_file.name).write_text("\n".join(out_lines))


def evaluate_model(
    weights: Path,
    data_yaml: Path,
    dataset_cfg: Dict[str, Any],
    split: str,
    img_size: int,
    batch_size: int,
    device: str,
    is_original: bool,
    index_map: Dict[int, int],
    output_dir: Path,
    speed_samples: int,
    logger,
) -> Dict[str, Any]:
    from ultralytics import YOLO

    model = YOLO(str(weights))

    if is_original:
        # The original model has a different `nc`/taxonomy than the target
        # dataset. We run inference ourselves (rather than model.val on the
        # target-labeled data.yaml, which assumes matching taxonomies),
        # remap predicted classes into the 7-class space, and compute
        # metrics manually against ground truth.
        metrics = evaluate_with_remapping(model, dataset_cfg, split, img_size, device, index_map, output_dir, logger)
    else:
        val_results = model.val(
            data=str(data_yaml),
            split=split,
            imgsz=img_size,
            batch=batch_size,
            device=device,
            plots=False,
            project=str(output_dir),
            name="finetuned_val",
            exist_ok=True,
        )
        box = val_results.box
        p, r = float(box.mp), float(box.mr)
        metrics = {
            "precision": p,
            "recall": r,
            "f1": (2 * p * r / (p + r)) if (p + r) > 0 else 0.0,
            "ap50": float(box.map50),
            "ap75": float(box.map75),
            "ap50_95": float(box.map),
        }

    # Speed benchmark (shared logic for both models)
    images_dir = Path(dataset_cfg[split])
    image_paths = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    sample = image_paths[:speed_samples] if len(image_paths) > speed_samples else image_paths

    for p in sample[: min(5, len(sample))]:
        model.predict(source=str(p), imgsz=img_size, device=device, verbose=False)

    start = time.perf_counter()
    for p in sample:
        model.predict(source=str(p), imgsz=img_size, device=device, verbose=False)
    elapsed = time.perf_counter() - start
    n = max(len(sample), 1)
    avg_time_s = elapsed / n

    metrics["fps"] = (1.0 / avg_time_s) if avg_time_s > 0 else float("inf")
    metrics["latency_ms"] = avg_time_s * 1000.0
    metrics["num_parameters"] = count_parameters(model)
    metrics["gflops"] = get_gflops(model)

    return metrics


def evaluate_with_remapping(
    model, dataset_cfg: Dict[str, Any], split: str, img_size: int, device: str, index_map: Dict[int, int], output_dir: Path, logger
) -> Dict[str, Any]:
    """
    Manually compute precision/recall/AP by predicting with the original
    (13-class) model, remapping predictions into the 7-class taxonomy, and
    comparing against the 7-class ground-truth labels via IoU matching at
    multiple IoU thresholds (to approximate AP50 / AP75 / AP50:95).
    """
    import numpy as np

    images_dir = Path(dataset_cfg[split])
    labels_dir = Path(dataset_cfg["path"]) / split / "labels"
    image_paths = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])

    iou_thresholds = np.linspace(0.5, 0.95, 10)  # for AP50:95
    tp_counts = {round(t, 2): 0 for t in iou_thresholds}
    fp_counts = {round(t, 2): 0 for t in iou_thresholds}
    fn_counts = {round(t, 2): 0 for t in iou_thresholds}

    def iou_xyxy(a, b) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    for img_path in image_paths:
        label_path = labels_dir / f"{img_path.stem}.txt"
        gt_boxes = []
        if label_path.exists():
            import cv2

            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            for line in label_path.read_text().strip().splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                cls_id, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
                x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
                x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
                gt_boxes.append((cls_id, (x1, y1, x2, y2)))

        preds = model.predict(source=str(img_path), conf=0.25, device=device, imgsz=img_size, verbose=False)[0]
        pred_boxes = []
        if preds.boxes is not None:
            for box, cls_id in zip(preds.boxes.xyxy.tolist(), preds.boxes.cls.tolist()):
                orig_cls = int(cls_id)
                if orig_cls in index_map:
                    pred_boxes.append((index_map[orig_cls], tuple(box)))
                # predictions for classes with no target mapping are dropped

        for thr in iou_thresholds:
            thr_key = round(float(thr), 2)
            matched_gt = set()
            matched_pred = set()
            for pi, (p_cls, p_box) in enumerate(pred_boxes):
                best_iou, best_gi = 0.0, -1
                for gi, (g_cls, g_box) in enumerate(gt_boxes):
                    if gi in matched_gt or g_cls != p_cls:
                        continue
                    iou = iou_xyxy(p_box, g_box)
                    if iou > best_iou:
                        best_iou, best_gi = iou, gi
                if best_iou >= thr:
                    matched_gt.add(best_gi)
                    matched_pred.add(pi)
            tp_counts[thr_key] += len(matched_pred)
            fp_counts[thr_key] += len(pred_boxes) - len(matched_pred)
            fn_counts[thr_key] += len(gt_boxes) - len(matched_gt)

    def precision_recall_at(thr_key):
        tp, fp, fn = tp_counts[thr_key], fp_counts[thr_key], fn_counts[thr_key]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        return p, r

    ap_per_thr = {}
    for thr in iou_thresholds:
        thr_key = round(float(thr), 2)
        p, r = precision_recall_at(thr_key)
        # Simplified single-point AP approximation (precision at achieved recall)
        ap_per_thr[thr_key] = p

    ap50 = ap_per_thr[round(0.5, 2)]
    ap75 = ap_per_thr[round(0.75, 2)]
    ap50_95 = float(np.mean(list(ap_per_thr.values())))

    p50, r50 = precision_recall_at(round(0.5, 2))
    f1_50 = (2 * p50 * r50 / (p50 + r50)) if (p50 + r50) > 0 else 0.0

    logger.info(
        "NOTE: original-model metrics use a simplified IoU-matching approximation "
        "(single-point precision/recall per IoU threshold) since Ultralytics' native "
        "val() cannot be used across mismatched class taxonomies. Fine-tuned model "
        "metrics use Ultralytics' full native AP computation. Treat the original-model "
        "numbers as directionally indicative rather than bit-exact COCO AP."
    )

    return {
        "precision": p50,
        "recall": r50,
        "f1": f1_50,
        "ap50": ap50,
        "ap75": ap75,
        "ap50_95": ap50_95,
    }


def main() -> None:
    args = parse_args()
    logger = setup_logger("benchmark")

    data_yaml_template = args.data if args.data.is_absolute() else PROJECT_ROOT / args.data
    dataset_cfg = load_yaml(data_yaml_template)
    
    # Convert all paths to absolute so Ultralytics finds them from any working directory
    dataset_root = data_yaml_template.parent / dataset_cfg.get("path", ".")
    dataset_cfg["path"] = str(dataset_root.resolve())
    for key in ["train", "val", "test"]:
        if key in dataset_cfg:
            dataset_cfg[key] = str((dataset_root / dataset_cfg[key]).resolve())
    
    # Write a temporary dataset yaml with absolute paths
    data_yaml_absolute = PROJECT_ROOT / ".dataset_abs.yaml"
    from utils import save_yaml
    save_yaml(dataset_cfg, data_yaml_absolute)
    
    names = dataset_cfg["names"]
    target_classes = [names[i] for i in sorted(names)] if isinstance(names, dict) else names
    index_map = build_source_to_target_index_map(target_classes=target_classes)
    logger.info(f"BMD-45 -> target class index map (original class id -> target class id): {index_map}")
    logger.info(
        "Original-model classes with no target equivalent are dropped; the target "
        "class 'Pedestrian' has no BMD-45 source and can never be predicted by the "
        "original model (expected)."
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Evaluating ORIGINAL model: {args.original}")
    original_metrics = evaluate_model(
        args.original, data_yaml_absolute, dataset_cfg, args.split, args.img_size, args.batch_size, args.device,
        is_original=True, index_map=index_map, output_dir=args.output.parent / "original",
        speed_samples=args.speed_samples, logger=logger,
    )

    logger.info(f"Evaluating FINE-TUNED model: {args.finetuned}")
    finetuned_metrics = evaluate_model(
        args.finetuned, data_yaml_absolute, dataset_cfg, args.split, args.img_size, args.batch_size, args.device,
        is_original=False, index_map=index_map, output_dir=args.output.parent / "finetuned",
        speed_samples=args.speed_samples, logger=logger,
    )

    rows = [
        {"metric": "Precision", "original_bmd45": original_metrics["precision"], "finetuned": finetuned_metrics["precision"]},
        {"metric": "Recall", "original_bmd45": original_metrics["recall"], "finetuned": finetuned_metrics["recall"]},
        {"metric": "F1", "original_bmd45": original_metrics["f1"], "finetuned": finetuned_metrics["f1"]},
        {"metric": "AP50", "original_bmd45": original_metrics["ap50"], "finetuned": finetuned_metrics["ap50"]},
        {"metric": "AP75", "original_bmd45": original_metrics["ap75"], "finetuned": finetuned_metrics["ap75"]},
        {"metric": "AP50:95", "original_bmd45": original_metrics["ap50_95"], "finetuned": finetuned_metrics["ap50_95"]},
        {"metric": "FPS", "original_bmd45": original_metrics["fps"], "finetuned": finetuned_metrics["fps"]},
        {"metric": "Latency (ms)", "original_bmd45": original_metrics["latency_ms"], "finetuned": finetuned_metrics["latency_ms"]},
        {"metric": "Parameters", "original_bmd45": original_metrics["num_parameters"], "finetuned": finetuned_metrics["num_parameters"]},
        {"metric": "GFLOPs", "original_bmd45": original_metrics["gflops"], "finetuned": finetuned_metrics["gflops"]},
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "original_bmd45", "finetuned"])
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"Comparison CSV written to: {args.output}")
    logger.info("Comparison table:")
    logger.info(f"{'Metric':<15}{'Original BMD-45':>18}{'Fine-tuned':>15}")
    for row in rows:
        logger.info(f"{row['metric']:<15}{str(row['original_bmd45']):>18}{str(row['finetuned']):>15}")


if __name__ == "__main__":
    main()