"""
evaluate_checkpoint.py
===========
Full evaluation of a trained (or pretrained) YOLOv12 checkpoint on a test
split. Produces:

    Detection metrics : Precision, Recall, F1
    AP metrics        : AP50, AP75, AP50:95 (COCO mAP), per-class AP
    Plots             : confusion matrix, PR curve, P curve, R curve,
                         F1 curve, confidence-based curves, prediction
                         visualizations (incl. false positives / negatives)
    Speed             : average inference time, FPS, latency per image
    Model stats       : parameter count, GFLOPs, GPU memory usage
    Interpretation    : a plain-English read of what the metrics imply

Usage
-----
python scripts/evaluation/evaluate_checkpoint.py --weights weights/best-3.pt --data configs/traffic_dataset.yaml --split test --output runs/eval/yolov12s_traffic-3
"""

from __future__ import annotations

import sys
import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_utils import (
    count_parameters,
    get_gflops,
    get_gpu_memory_mb,
    load_yaml,
    setup_logger,
)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a YOLOv12 checkpoint with full metric suite.")
    p.add_argument("--weights", type=Path, required=True, help="Path to .pt checkpoint to evaluate")
    p.add_argument("--data", type=Path, default=Path("configs/traffic_dataset.yaml"))
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--img-size", type=int, default=640)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--conf-thres", type=float, default=0.25, help="Confidence threshold used for FP/FN visualization")
    p.add_argument("--iou-thres", type=float, default=0.5, help="IoU threshold used for FP/FN visualization")
    p.add_argument("--num-vis", type=int, default=20, help="Number of prediction images to visualize")
    p.add_argument("--speed-samples", type=int, default=100, help="Number of images used for latency/FPS benchmark")
    p.add_argument("--output", type=Path, default=Path("runs/eval/exp"))
    return p.parse_args()


def run_ultralytics_val(weights: Path, data_yaml: Path, split: str, img_size: int, batch_size: int, device: str, output: Path):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=img_size,
        batch=batch_size,
        device=device,
        plots=True,           # produces confusion_matrix.png, PR_curve.png, P_curve.png, R_curve.png, F1_curve.png
        save_json=True,
        project=str(output.parent),
        name=output.name,
        exist_ok=True,
    )
    return model, metrics


def extract_core_metrics(metrics, class_names: List[str]) -> Dict[str, Any]:
    """Pull scalar + per-class metrics out of an Ultralytics DetMetrics object."""
    box = metrics.box  # ultralytics.utils.metrics.Metric-like container

    result: Dict[str, Any] = {
        "precision": float(box.mp),          # mean precision across classes
        "recall": float(box.mr),             # mean recall across classes
        "map50": float(box.map50),           # AP50 (mAP @ IoU 0.5)
        "map75": float(box.map75),           # AP75 (mAP @ IoU 0.75)
        "map50_95": float(box.map),          # COCO mAP (AP50:95)
    }

    # F1 = 2 * P * R / (P + R)
    p, r = result["precision"], result["recall"]
    result["f1"] = float(2 * p * r / (p + r)) if (p + r) > 0 else 0.0

    # Per-class AP50:95 (box.maps is an array indexed by class id)
    try:
        per_class_ap = {class_names[i]: float(ap) for i, ap in enumerate(box.maps)}
    except Exception:
        per_class_ap = {}
    result["per_class_ap50_95"] = per_class_ap

    return result


def benchmark_speed(model, image_paths: List[Path], img_size: int, device: str, n_samples: int) -> Dict[str, float]:
    """Measure average inference time / FPS / per-image latency over n_samples images."""
    sample_paths = image_paths[:n_samples] if len(image_paths) > n_samples else image_paths
    if not sample_paths:
        return {"avg_inference_time_ms": float("nan"), "fps": float("nan"), "latency_ms_per_image": float("nan")}

    # Warmup
    for p in sample_paths[: min(5, len(sample_paths))]:
        model.predict(source=str(p), imgsz=img_size, device=device, verbose=False)

    start = time.perf_counter()
    for p in sample_paths:
        model.predict(source=str(p), imgsz=img_size, device=device, verbose=False)
    elapsed = time.perf_counter() - start

    n = len(sample_paths)
    avg_time_s = elapsed / n
    return {
        "avg_inference_time_ms": avg_time_s * 1000.0,
        "fps": 1.0 / avg_time_s if avg_time_s > 0 else float("inf"),
        "latency_ms_per_image": avg_time_s * 1000.0,
        "n_images_benchmarked": n,
    }


def visualize_predictions(model, image_paths: List[Path], output_dir: Path, conf_thres: float, num_vis: int) -> None:
    """Save annotated prediction images (bounding boxes drawn) for qualitative review."""
    vis_dir = output_dir / "predictions"
    vis_dir.mkdir(parents=True, exist_ok=True)

    for img_path in image_paths[:num_vis]:
        model.predict(
            source=str(img_path),
            conf=conf_thres,
            save=True,
            project=str(vis_dir.parent),
            name=vis_dir.name,
            exist_ok=True,
            verbose=False,
        )


def find_false_positives_negatives(
    model, image_label_pairs, class_names: List[str], conf_thres: float, iou_thres: float, output_dir: Path
) -> Dict[str, int]:
    """
    Lightweight FP/FN analysis: for each image, match predictions to ground
    truth via IoU and log unmatched predictions (false positives) and
    unmatched ground truths (false negatives). Saves a JSON summary and a
    handful of annotated example images.
    """
    import cv2

    def iou_xyxy(a, b) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
        inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
        inter_w, inter_h = max(0.0, inter_x2 - inter_x1), max(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter_area
        return inter_area / union if union > 0 else 0.0

    fp_dir = output_dir / "false_positives"
    fn_dir = output_dir / "false_negatives"
    fp_dir.mkdir(parents=True, exist_ok=True)
    fn_dir.mkdir(parents=True, exist_ok=True)

    total_fp, total_fn, total_tp = 0, 0, 0

    for img_path, label_path in image_label_pairs:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        gt_boxes = []
        if label_path.exists():
            for line in label_path.read_text().strip().splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                cls_id, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
                x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
                x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
                gt_boxes.append((cls_id, (x1, y1, x2, y2)))

        preds = model.predict(source=str(img_path), conf=conf_thres, verbose=False)[0]
        pred_boxes = []
        if preds.boxes is not None:
            for box, cls_id in zip(preds.boxes.xyxy.tolist(), preds.boxes.cls.tolist()):
                pred_boxes.append((int(cls_id), tuple(box)))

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
            if best_iou >= iou_thres:
                matched_gt.add(best_gi)
                matched_pred.add(pi)

        fp = [pred_boxes[i] for i in range(len(pred_boxes)) if i not in matched_pred]
        fn = [gt_boxes[i] for i in range(len(gt_boxes)) if i not in matched_gt]
        tp = len(matched_pred)

        total_fp += len(fp)
        total_fn += len(fn)
        total_tp += tp

        if fp:
            annotated = img.copy()
            for cls_id, (x1, y1, x2, y2) in fp:
                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
                label = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
                cv2.putText(annotated, f"FP:{label}", (int(x1), max(0, int(y1) - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            cv2.imwrite(str(fp_dir / img_path.name), annotated)

        if fn:
            annotated = img.copy()
            for cls_id, (x1, y1, x2, y2) in fn:
                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
                label = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
                cv2.putText(annotated, f"FN:{label}", (int(x1), max(0, int(y1) - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            cv2.imwrite(str(fn_dir / img_path.name), annotated)

    return {"true_positives": total_tp, "false_positives": total_fp, "false_negatives": total_fn}


def interpret_metrics(m: Dict[str, Any]) -> List[str]:
    """Generate a plain-English interpretation of the computed metrics."""
    notes: List[str] = []
    p, r, ap50, ap75, ap5095 = m["precision"], m["recall"], m["map50"], m["map75"], m["map50_95"]

    # Precision / Recall trade-off
    if p >= 0.8 and r < 0.6:
        notes.append(
            "High precision, low recall -> the model is conservative: it only fires when confident, "
            "so it misses a meaningful number of vehicles/pedestrians (false negatives)."
        )
    elif r >= 0.8 and p < 0.6:
        notes.append(
            "High recall, low precision -> the model finds most objects but also raises many false alarms "
            "(false positives)."
        )
    elif p >= 0.8 and r >= 0.8:
        notes.append("High precision AND high recall -> this is the best overall detector profile.")
    else:
        notes.append("Precision and recall are both moderate/low -> there is room to improve on both fronts.")

    # AP50 vs AP50:95 gap -> localization quality
    gap = ap50 - ap5095
    if ap50 >= 0.8:
        notes.append("High AP50 -> the model is good at detecting *that an object is present* at a loose IoU.")
    if gap >= 0.2:
        notes.append(
            f"Large gap between AP50 ({ap50:.3f}) and AP50:95 ({ap5095:.3f}) -> objects are being detected "
            "but bounding-box localization is imprecise (boxes are loose / misaligned)."
        )
    if ap75 >= 0.6:
        notes.append(f"High AP75 ({ap75:.3f}) -> bounding boxes are tightly and accurately localized.")

    if ap50 >= 0.8 and ap75 >= 0.6 and ap5095 >= 0.5:
        notes.append("High AP50 + high AP75 + high AP50:95 -> excellent detector overall (classification and localization both strong).")

    # Classification-only vs localization-only vs both vs neither
    good_classification = ap50 >= 0.75          # can tell "is it there" at loose IoU
    good_localization = (ap75 / ap50) >= 0.7 if ap50 > 0 else False  # AP75 holds up relative to AP50

    if good_classification and good_localization:
        verdict = "Good at BOTH classification and localization."
    elif good_classification and not good_localization:
        verdict = "Good at CLASSIFICATION (finds/labels objects) but WEAK at LOCALIZATION (boxes are imprecise)."
    elif not good_classification and good_localization:
        verdict = "Weak at CLASSIFICATION/detection overall, but when it does detect, localization is comparatively precise."
    else:
        verdict = "Weak at BOTH classification and localization -> the model needs more training data, epochs, or capacity."

    notes.append(f"Overall verdict: {verdict}")
    return notes


def main() -> None:
    args = parse_args()
    logger = setup_logger("evaluate", log_file=args.output / "evaluate.log")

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
    logger.info(f"Temporary dataset yaml with absolute paths written to: {data_yaml_absolute}")
    
    class_names = [dataset_cfg["names"][i] for i in sorted(dataset_cfg["names"])] if isinstance(dataset_cfg["names"], dict) else list(dataset_cfg["names"])

    args.output.mkdir(parents=True, exist_ok=True)

    logger.info(f"Evaluating checkpoint: {args.weights}")
    model, metrics = run_ultralytics_val(
        args.weights, data_yaml_absolute, args.split, args.img_size, args.batch_size, args.device, args.output
    )

    core_metrics = extract_core_metrics(metrics, class_names)
    logger.info("Core metrics:")
    for k, v in core_metrics.items():
        if k != "per_class_ap50_95":
            logger.info(f"    {k}: {v:.4f}")
    logger.info(f"    per_class_ap50_95: {core_metrics['per_class_ap50_95']}")

    # Resolve dataset split image directory for speed/FP-FN analysis
    split_images_dir = Path(dataset_cfg[args.split])
    split_labels_dir = split_images_dir.parent / "labels"
    image_paths = sorted([p for p in split_images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    label_paths = [split_labels_dir / f"{p.stem}.txt" for p in image_paths]
    pairs = list(zip(image_paths, label_paths))

    logger.info(f"Benchmarking inference speed on up to {args.speed_samples} images...")
    speed_stats = benchmark_speed(model, image_paths, args.img_size, args.device, args.speed_samples)
    logger.info(f"Speed stats: {speed_stats}")

    logger.info("Generating prediction visualizations...")
    visualize_predictions(model, image_paths, args.output, args.conf_thres, args.num_vis)

    logger.info("Running false-positive / false-negative analysis...")
    fp_fn_stats = find_false_positives_negatives(
        model, pairs[: max(args.num_vis, 20)], class_names, args.conf_thres, args.iou_thres, args.output
    )
    logger.info(f"FP/FN stats (on sampled subset): {fp_fn_stats}")

    n_params = count_parameters(model)
    gflops = get_gflops(model)
    gpu_mem = get_gpu_memory_mb()

    hardware_stats = {
        "num_parameters": n_params,
        "gflops": gflops,
        "gpu_memory_mb": gpu_mem,
    }
    logger.info(f"Hardware/model stats: {hardware_stats}")

    interpretation = interpret_metrics(core_metrics)
    logger.info("Interpretation:")
    for line in interpretation:
        logger.info(f"    - {line}")

    summary = {
        "weights": str(args.weights),
        "split": args.split,
        "metrics": core_metrics,
        "speed": speed_stats,
        "fp_fn": fp_fn_stats,
        "hardware": hardware_stats,
        "interpretation": interpretation,
    }
    summary_path = args.output / "evaluation_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info(f"Full evaluation summary saved to: {summary_path}")
    logger.info(
        f"Ultralytics-native plots (confusion_matrix.png, PR_curve.png, P_curve.png, "
        f"R_curve.png, F1_curve.png, results.png, labels.jpg, labels_correlogram.jpg) "
        f"are saved under: {args.output}"
    )


if __name__ == "__main__":
    main()