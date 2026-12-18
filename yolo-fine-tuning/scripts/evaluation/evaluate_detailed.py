"""
evaluate_detailed.py
====================
Compute mAP on the Test folder and compare fine-tuned model against BMD-45 pretrained.

ROBUST VERSION - Handles both models gracefully with proper error handling.

Usage
-----
python scripts/evaluation/evaluate_detailed.py --finetuned-weights weights/best.pt --bmd45-weights weights/yolov12s_bmd45.pt --test-dir Test/batliboi_157_7pm --output runs/eval/detailed --conf 0.25
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from PIL import Image


BMD45_TO_TARGET = {
    "Hatchback": "Car", "Sedan": "Car", "SUV": "Car", "MUV": "Car", "Van": "Car",
    "Truck": "HCV", "Tempo-traveller": "HCV",
    "Bus": "Bus", "Mini-bus": "Bus",
    "Three-wheeler": "Three-wheeler", "Two-wheeler": "Two-wheeler", "Bicycle": "Two-wheeler",
    "LCV": "LCV",
}


def normalize_name(name: str) -> str:
    return "".join(ch.lower() for ch in name if ch.isalnum())


def normalize_class_names(names) -> Dict[int, str]:
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {i: str(name) for i, name in enumerate(names)}


def build_filtered_class_names(class_names: Dict[int, str], excluded_name: str) -> Dict[int, str]:
    filtered = [name for _, name in sorted(class_names.items()) if normalize_name(name) != normalize_name(excluded_name)]
    return {i: name for i, name in enumerate(filtered)}


def xywhn_to_xyxy(cx: float, cy: float, bw: float, bh: float, width: int, height: int) -> tuple[float, float, float, float]:
    x1 = (cx - bw / 2.0) * width
    y1 = (cy - bh / 2.0) * height
    x2 = (cx + bw / 2.0) * width
    y2 = (cy + bh / 2.0) * height
    return x1, y1, x2, y2


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    if recall.size == 0 or precision.size == 0:
        return 0.0

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))

    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    if idx.size == 0:
        return 0.0
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def box_iou_xyxy(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def match_predictions(
    preds: list[tuple[int, float, tuple[float, float, float, float]]],
    gt_by_image: Dict[int, list[tuple[float, float, float, float]]],
    iou_threshold: float,
    confidence_threshold: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Match confidence-sorted predictions to GT, one prediction per GT box."""
    tp = []
    fp = []
    matched = {
        image_idx: np.zeros(len(boxes), dtype=bool)
        for image_idx, boxes in gt_by_image.items()
    }

    for image_idx, confidence, pred_box in preds:
        if confidence < confidence_threshold:
            continue
        gt_boxes = gt_by_image.get(image_idx, [])
        if not gt_boxes:
            tp.append(0)
            fp.append(1)
            continue

        best_iou = 0.0
        best_idx = -1
        matched_flags = matched[image_idx]
        for gi, gt_box in enumerate(gt_boxes):
            if matched_flags[gi]:
                continue
            iou = box_iou_xyxy(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_idx = gi

        if best_iou >= iou_threshold and best_idx >= 0:
            tp.append(1)
            fp.append(0)
            matched_flags[best_idx] = True
        else:
            tp.append(0)
            fp.append(1)

    return np.asarray(tp, dtype=float), np.asarray(fp, dtype=float)


def evaluate_remapped_model(
    model,
    test_images: Path,
    test_labels: Path,
    class_names: Dict[int, str],
    args: argparse.Namespace,
    logger: logging.Logger,
    model_name: str = "baseline",
    pred_class_remap: Optional[Dict[int, int]] = None,
    label_class_remap: Optional[Dict[int, int]] = None,
) -> Optional[Dict]:
    """Evaluate a model by manually matching predictions against GT labels."""
    logger.info(f"\n{'='*80}")
    logger.info(f"EVALUATING: {model_name}")
    logger.info(f"{'='*80}")
    logger.info(f"Model classes: {model.names}")

    if pred_class_remap is None:
        pred_class_remap = {i: i for i in class_names}
    if label_class_remap is None:
        label_class_remap = {i: i for i in class_names}
    if not pred_class_remap or not label_class_remap:
        logger.error(f"Could not build class remapping for {model_name}")
        return None

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_paths = sorted([p for p in test_images.rglob("*") if p.is_file() and p.suffix.lower() in image_exts])
    if not image_paths:
        logger.error(f"No images found for {model_name}")
        return None

    preds_by_class: Dict[int, list[tuple[int, float, tuple[float, float, float, float]]]] = {i: [] for i in class_names}
    gts_by_class_image: Dict[int, Dict[int, list[tuple[float, float, float, float]]]] = {i: {} for i in class_names}
    gt_count_by_class = {i: 0 for i in class_names}

    import cv2

    # AP needs the full confidence ranking. Operating-point P/R is calculated
    # separately below using --conf (and optional sweep thresholds).
    prediction_conf = 0.001
    skipped_unreadable = 0
    processed_images = 0
    chunk_size = max(int(args.batch_size), 1)

    for chunk_start in range(0, len(image_paths), chunk_size):
        chunk_paths = image_paths[chunk_start:chunk_start + chunk_size]
        batch_images = []
        batch_indices = []
        batch_sizes = []

        for image_idx, image_path in enumerate(chunk_paths, start=chunk_start):
            label_path = test_labels / image_path.relative_to(test_images).with_suffix(".txt")
            img = cv2.imread(str(image_path))
            if img is None:
                skipped_unreadable += 1
                logger.warning(f"Skipping unreadable image {image_path}")
                continue

            height, width = img.shape[:2]
            if label_path.exists():
                for line in label_path.read_text().splitlines():
                    parts = line.split()
                    if len(parts) != 5:
                        continue
                    try:
                        src_cls = int(float(parts[0]))
                        cx, cy, bw, bh = map(float, parts[1:])
                    except Exception:
                        continue
                    tgt_cls = label_class_remap.get(src_cls)
                    if tgt_cls is None:
                        continue
                    box = xywhn_to_xyxy(cx, cy, bw, bh, width, height)
                    gts_by_class_image.setdefault(tgt_cls, {}).setdefault(image_idx, []).append(box)
                    gt_count_by_class[tgt_cls] += 1

            batch_images.append(img)
            batch_indices.append(image_idx)
            batch_sizes.append((width, height))

        if not batch_images:
            continue

        try:
            results = model.predict(
                source=batch_images,
                imgsz=args.img_size,
                conf=prediction_conf,
                device=args.device,
                verbose=False,
                batch=len(batch_images),
            )
        except Exception as e:
            logger.warning(f"Prediction batch failed for {model_name}: {e}")
            continue

        for image_idx, result in zip(batch_indices, results):
            processed_images += 1
            if getattr(result, "boxes", None) is None:
                continue

            boxes_xyxy = result.boxes.xyxy.tolist()
            boxes_cls = result.boxes.cls.tolist()
            boxes_conf = result.boxes.conf.tolist()

            for box, cls_id, conf in zip(boxes_xyxy, boxes_cls, boxes_conf):
                src_cls = int(cls_id)
                tgt_cls = pred_class_remap.get(src_cls)
                if tgt_cls is None:
                    continue
                preds_by_class[tgt_cls].append((image_idx, float(conf), tuple(map(float, box))))

    iou_thresholds = [round(float(t), 2) for t in np.arange(0.5, 0.96, 0.05)]
    ap_by_class = {i: {} for i in class_names}
    precision_by_class = {}
    recall_by_class = {}

    for class_id in class_names:
        preds = sorted(preds_by_class[class_id], key=lambda x: x[1], reverse=True)
        n_gt = gt_count_by_class[class_id]

        for thr in iou_thresholds:
            tp, fp = match_predictions(preds, gts_by_class_image.get(class_id, {}), thr)

            if n_gt == 0:
                precision = 0.0
                recall = 0.0
                ap = 0.0
            else:
                tp_cum = np.cumsum(tp, dtype=float)
                fp_cum = np.cumsum(fp, dtype=float)
                recall_curve = tp_cum / max(float(n_gt), 1.0)
                precision_curve = tp_cum / np.maximum(tp_cum + fp_cum, 1.0)
                precision = float(precision_curve[-1]) if precision_curve.size else 0.0
                recall = float(recall_curve[-1]) if recall_curve.size else 0.0
                ap = compute_ap(recall_curve, precision_curve)

            ap_by_class[class_id][thr] = ap
            if thr == 0.5:
                # These are retained only for the PR curve. The reported
                # operating point is recomputed at the requested confidence.
                precision_by_class[class_id] = precision
                recall_by_class[class_id] = recall

    valid_class_ids = [cid for cid, count in gt_count_by_class.items() if count > 0]
    if not valid_class_ids:
        logger.error(f"No valid ground truth classes found for {model_name}")
        return None

    def operating_metrics(confidence_threshold: float) -> tuple[float, float]:
        per_class_precision = []
        per_class_recall = []
        for class_id in valid_class_ids:
            tp, fp = match_predictions(
                sorted(preds_by_class[class_id], key=lambda x: x[1], reverse=True),
                gts_by_class_image.get(class_id, {}),
                iou_threshold=0.5,
                confidence_threshold=confidence_threshold,
            )
            tp_total = float(tp.sum())
            fp_total = float(fp.sum())
            per_class_precision.append(tp_total / max(tp_total + fp_total, 1.0))
            per_class_recall.append(tp_total / float(gt_count_by_class[class_id]))
        return float(np.mean(per_class_precision)), float(np.mean(per_class_recall))

    precision, recall = operating_metrics(float(args.conf))
    ap50 = float(np.mean([ap_by_class[cid][0.5] for cid in valid_class_ids]))
    ap75 = float(np.mean([ap_by_class[cid][0.75] for cid in valid_class_ids]))
    ap50_95 = float(np.mean([np.mean(list(ap_by_class[cid].values())) for cid in valid_class_ids]))

    per_class_ap = {class_names[i]: float(np.mean(list(ap_by_class[i].values()))) for i in class_names}

    logger.info(f"\n{model_name} - Core metrics:")
    logger.info(f"    precision: {precision:.4f}")
    logger.info(f"    recall: {recall:.4f}")
    logger.info(f"    map50: {ap50:.4f}")
    logger.info(f"    map75: {ap75:.4f}")
    logger.info(f"    map50_95: {ap50_95:.4f}")
    logger.info(f"    per_class_ap50_95: {per_class_ap}")
    logger.info(f"    processed_images: {processed_images}")
    logger.info(f"    skipped_unreadable: {skipped_unreadable}")

    confidence_sweep = {}
    if args.confidence_sweep:
        logger.info("    confidence sweep (IoU=0.50):")
        for threshold in (0.001, 0.05, 0.10, 0.25, 0.50):
            sweep_precision, sweep_recall = operating_metrics(threshold)
            confidence_sweep[str(threshold)] = {
                "precision": sweep_precision,
                "recall": sweep_recall,
            }
            logger.info(f"        conf={threshold:.3f} | P={sweep_precision:.4f} | R={sweep_recall:.4f}")

    return {
        "model_name": model_name,
        "precision": precision,
        "recall": recall,
        "map50": ap50,
        "map75": ap75,
        "map50_95": ap50_95,
        "per_class_ap50_95": per_class_ap,
        "processed_images": processed_images,
        "skipped_unreadable": skipped_unreadable,
        "confidence_sweep": confidence_sweep,
    }


def setup_logger(name: str, output_dir: Path) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    
    if logger.handlers:
        return logger
    
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)
    
    file_handler = logging.FileHandler(output_dir / "evaluation.log")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    
    return logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate fine-tuned model and compare with BMD-45 pretrained.")
    p.add_argument("--finetuned-weights", type=Path, required=True, help="Path to fine-tuned .pt checkpoint")
    p.add_argument("--bmd45-weights", type=Path, default=Path("weights/yolov12s_bmd45.pt"), help="Path to BMD-45 pretrained .pt (optional)")
    p.add_argument("--test-dir", type=Path, default=Path("Test/batliboi_157_7pm"), help="Path to test folder with images/ and labels/")
    p.add_argument("--test-images", type=Path, default=None)
    p.add_argument("--test-labels", type=Path, default=None)
    p.add_argument("--output", type=Path, default=Path("runs/eval/detailed"))
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--img-size", type=int, default=640)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--confidence-sweep", action="store_true", help="Report exact P/R at standard confidence thresholds.")
    return p.parse_args()


def resolve_test_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    if args.test_images is not None and args.test_labels is not None:
        return args.test_images, args.test_labels
    return args.test_dir / "images", args.test_dir / "labels"


def create_temp_dataset_yaml(test_images: Path, class_names: Dict[int, str], output_dir: Path) -> Path:
    import yaml
    dataset_root = test_images.parent
    dataset_cfg = {
        "path": str(dataset_root.resolve()),
        "train": str(test_images.resolve()),
        "val": str(test_images.resolve()),
        "test": str(test_images.resolve()),
        "nc": len(class_names),
        "names": {i: class_names[i] for i in sorted(class_names.keys())},
    }
    yaml_path = output_dir / ".temp_dataset.yaml"
    with open(yaml_path, "w") as f:
        yaml.safe_dump(dataset_cfg, f)
    return yaml_path


def build_index_map(source_class_names: Dict[int, str], target_class_names: Dict[int, str]) -> Dict[int, int]:
    target_index = {normalize_name(name): idx for idx, name in target_class_names.items()}
    source_to_target_name = {normalize_name(src): tgt for src, tgt in BMD45_TO_TARGET.items()}
    
    index_map: Dict[int, int] = {}
    for source_id, source_name in sorted(source_class_names.items()):
        target_name = source_to_target_name.get(normalize_name(source_name))
        if target_name is None:
            continue
        target_id = target_index.get(normalize_name(target_name))
        if target_id is not None:
            index_map[source_id] = target_id
    return index_map


def hardlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def copy_and_remap_labels(test_images: Path, test_labels: Path, remapped_root: Path, index_map: Dict[int, int]) -> None:
    remapped_images_dir = remapped_root / "images"
    remapped_labels_dir = remapped_root / "labels"
    remapped_images_dir.mkdir(parents=True, exist_ok=True)
    remapped_labels_dir.mkdir(parents=True, exist_ok=True)
    
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_paths = sorted([p for p in test_images.rglob("*") if p.is_file() and p.suffix.lower() in image_exts])
    
    for image_path in image_paths:
        rel_path = image_path.relative_to(test_images)
        hardlink_or_copy(image_path, remapped_images_dir / rel_path)
        
        src_label = test_labels / rel_path.with_suffix(".txt")
        dst_label = remapped_labels_dir / rel_path.with_suffix(".txt")
        dst_label.parent.mkdir(parents=True, exist_ok=True)
        
        if not src_label.exists():
            dst_label.write_text("")
            continue
        
        out_lines = []
        for line in src_label.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                src_id = int(float(parts[0]))
            except Exception:
                continue
            if src_id not in index_map:
                continue
            dst_id = index_map[src_id]
            out_lines.append(" ".join([str(dst_id)] + parts[1:]))
        
        dst_label.write_text("\n".join(out_lines))


def create_remapped_dataset_yaml(test_images: Path, test_labels: Path, class_names: Dict[int, str], output_dir: Path) -> Optional[Path]:
    import yaml
    
    index_map = build_bmd45_to_target_index_map(class_names)
    if not index_map:
        return None
    
    remapped_root = Path(tempfile.mkdtemp(prefix="bmd45_eval_", dir=str(output_dir)))
    copy_and_remap_labels(test_images, test_labels, remapped_root, index_map)
    
    dataset_cfg = {
        "path": str(remapped_root.resolve()),
        "train": "images",
        "val": "images",
        "test": "images",
        "nc": len(class_names),
        "names": {i: class_names[i] for i in sorted(class_names.keys())},
    }
    
    yaml_path = output_dir / ".temp_dataset.bmd45.yaml"
    with open(yaml_path, "w") as f:
        yaml.safe_dump(dataset_cfg, f)
    
    return yaml_path


def evaluate_model(model, yaml_path: Path, class_names: Dict[int, str], args: argparse.Namespace, logger: logging.Logger, model_name: str = "model") -> Optional[Dict]:
    """Evaluate a single model with error handling."""
    logger.info(f"\n{'='*80}")
    logger.info(f"EVALUATING: {model_name}")
    logger.info(f"{'='*80}")
    logger.info(f"Model classes: {model.names}")
    
    try:
        logger.info("Running validation...")
        val_results = model.val(
            data=str(yaml_path),
            split="val",
            imgsz=args.img_size,
            batch=args.batch_size,
            conf=args.conf,
            device=args.device,
            plots=False,
            save_json=False,
            project=str(args.output),
            name=f"val_{model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')}",
            exist_ok=True,
        )
        
        if not hasattr(val_results, 'box') or val_results.box is None:
            logger.error(f"Validation failed for {model_name}: no box metrics")
            return None
        
        box = val_results.box
        precision = float(box.mp) if hasattr(box, 'mp') else 0.0
        recall = float(box.mr) if hasattr(box, 'mr') else 0.0
        ap50 = float(box.map50) if hasattr(box, 'map50') else 0.0
        ap75 = float(box.map75) if hasattr(box, 'map75') else 0.0
        ap50_95 = float(box.map) if hasattr(box, 'map') else 0.0
        
        per_class_ap = {}
        if hasattr(box, 'maps') and box.maps is not None:
            try:
                per_class_ap = {class_names[i]: float(ap) for i, ap in enumerate(box.maps) if i in class_names}
            except Exception as e:
                logger.warning(f"Per-class AP extraction warning: {e}")
        
        logger.info(f"\n{model_name} - Core metrics:")
        logger.info(f"    precision: {precision:.4f}")
        logger.info(f"    recall: {recall:.4f}")
        logger.info(f"    map50: {ap50:.4f}")
        logger.info(f"    map75: {ap75:.4f}")
        logger.info(f"    map50_95: {ap50_95:.4f}")
        logger.info(f"    per_class_ap50_95: {per_class_ap}")
        
        return {
            "model_name": model_name,
            "precision": precision,
            "recall": recall,
            "map50": ap50,
            "map75": ap75,
            "map50_95": ap50_95,
            "per_class_ap50_95": per_class_ap,
        }
    
    except Exception as e:
        logger.error(f"Error evaluating {model_name}: {e}")
        return None


def main() -> None:
    args = parse_args()
    logger = setup_logger("evaluate", args.output)
    
    logger.info("=" * 80)
    logger.info("EVALUATION WITH COCO mAP - Fine-tuned vs BMD-45 Comparison (ROBUST)")
    logger.info("=" * 80)
    
    test_images, test_labels = resolve_test_paths(args)
    if not test_images.exists() or not test_labels.exists():
        logger.error(f"Test paths not found: images={test_images.exists()}, labels={test_labels.exists()}")
        return
    
    from ultralytics import YOLO

    # Evaluate fine-tuned model
    try:
        finetuned_model = YOLO(str(args.finetuned_weights))
        logger.info(f"Loaded fine-tuned model: {args.finetuned_weights}")
        class_names = normalize_class_names(finetuned_model.names)
        finetuned_results = evaluate_remapped_model(
            finetuned_model,
            test_images,
            test_labels,
            class_names,
            args,
            logger,
            "Fine-tuned Model",
            pred_class_remap={i: i for i in class_names},
            label_class_remap={i: i for i in class_names},
        )
    except Exception as e:
        logger.error(f"Failed to evaluate fine-tuned model: {e}")
        finetuned_results = None
    
    # Evaluate BMD-45 model (optional)
    bmd45_results = None
    
    
    if args.bmd45_weights.exists():
        logger.info(f"\nFound BMD-45 model at: {args.bmd45_weights}")
        try:
            bmd45_model = YOLO(str(args.bmd45_weights))
            logger.info("Loaded BMD-45 model")
            bmd45_class_names_6 = build_filtered_class_names(class_names, "Pedestrian")
            logger.info(f"BMD-45 evaluation classes (6-class, no Pedestrian): {bmd45_class_names_6}")
            bmd45_pred_remap = build_index_map(normalize_class_names(bmd45_model.names), bmd45_class_names_6)
            bmd45_label_remap = {i: i for i in range(len(bmd45_class_names_6))}
            bmd45_results = evaluate_remapped_model(
                bmd45_model,
                test_images,
                test_labels,
                bmd45_class_names_6,
                args,
                logger,
                "BMD-45 Pretrained (mapped to 6-class)",
                pred_class_remap=bmd45_pred_remap,
                label_class_remap=bmd45_label_remap,
            )
            if bmd45_results is not None:
                bmd45_results["per_class_ap50_95"]["Pedestrian"] = 0.0
                bmd45_results["pedestrian_ap50_95"] = 0.0
        except Exception as e:
            logger.warning(f"Could not evaluate BMD-45 model: {e}")
    else:
        logger.info(f"BMD-45 model not found at {args.bmd45_weights}. Skipping BMD-45 evaluation.")
    
    # Comparison table
    logger.info(f"\n{'='*80}")
    logger.info("COMPARISON TABLE")
    logger.info(f"{'='*80}")
    
    if finetuned_results and bmd45_results:
        logger.info(f"{'Metric':<20}{'Fine-tuned':>20}{'BMD-45':>20}{'Improvement':>15}")
        logger.info("-" * 75)
        
        for metric_name, metric_key in [("Precision", "precision"), ("Recall", "recall"), ("AP50", "map50"), ("AP75", "map75"), ("AP50:95", "map50_95")]:
            ft_val = finetuned_results[metric_key]
            bmd_val = bmd45_results[metric_key]
            improvement = ((ft_val - bmd_val) / bmd_val * 100) if bmd_val > 0 else 0
            logger.info(f"{metric_name:<20}{ft_val:>20.4f}{bmd_val:>20.4f}{improvement:>14.1f}%")
    
    elif finetuned_results:
        logger.info(f"{'Metric':<20}{'Fine-tuned':>20}")
        logger.info("-" * 40)
        for metric_name, metric_key in [("Precision", "precision"), ("Recall", "recall"), ("AP50", "map50"), ("AP75", "map75"), ("AP50:95", "map50_95")]:
            logger.info(f"{metric_name:<20}{finetuned_results[metric_key]:>20.4f}")
    
    # Save summary
    summary = {"fine_tuned": finetuned_results, "bmd45_remapped": bmd45_results}
    summary_path = args.output / "evaluation_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    
    logger.info(f"\nFull evaluation summary saved to: {summary_path}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
