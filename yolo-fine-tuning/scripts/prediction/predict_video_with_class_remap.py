"""
predict_video_with_class_remap.py
=================
Temporary inference script that corrects the class index mismatch.

The model was trained with this class order (actual labels):
  0: Car
  1: Bus
  2: HCV
  3: LCV
  4: Two-wheeler
  5: Three-wheeler
  6: Pedestrian

But the yaml expects this order:
  0: Car
  1: HCV
  2: Bus
  3: Three-wheeler
  4: Two-wheeler
  5: LCV
  6: Pedestrian

This script remaps predictions from the model's learned order to the yaml order
before displaying results.

Usage
-----
python scripts/prediction/predict_video_with_class_remap.py --weights runs/train/yolov12s_traffic/weights/best.pt --source videos/156-Batliboi-Char-Rasta-PTZ-1.AVI.mp4 --conf 0.25 --max-frames 100 --output runs/inference/corrected
"""

from __future__ import annotations

import sys
import argparse
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_utils import setup_logger


# Class index remapping: model's learned index -> correct yaml index
MODEL_TO_YAML_REMAP = {
    0: 0,  # Car -> Car
    1: 1,  # Bus -> Bus (keep same)
    2: 4,  # HCV -> Two-wheeler
    3: 5,  # LCV -> Three-wheeler
    4: 2,  # Two-wheeler -> HCV
    5: 3,  # Three-wheeler -> LCV
    6: 6,  # Pedestrian -> Pedestrian (keep same)
}

# Correct class names in model's learned order
CORRECT_CLASS_NAMES = [
    "Car",
    "Bus",
    "HCV",
    "LCV",
    "Three-wheeler",
    "Two-wheeler",
    "Pedestrian",
]


 
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run inference with class index remapping to correct the label mismatch."
    )
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True, help="Image, directory, or video path")
    p.add_argument("--img-size", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--save-txt", action="store_true", help="Also save raw YOLO-format predictions as .txt")
    p.add_argument(
        "--max-frames", type=int, default=None, help="Max number of frames to process from video (None = all frames)"
    )
    p.add_argument("--output", type=Path, default=Path("runs/inference/corrected"))
    return p.parse_args()
 
 
def process_video_frames(video_path: Path, max_frames: int, logger) -> str:
    """Extract first N frames from video and return directory path for inference."""
    import cv2
 
    frames_dir = Path(tempfile.gettempdir()) / f"yolo_frames_{video_path.stem}"
    frames_dir.mkdir(parents=True, exist_ok=True)
 
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
 
    frame_count = 0
    saved_count = 0
 
    logger.info(f"Extracting first {max_frames} frames from {video_path.name}...")
 
    while saved_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
 
        frame_path = frames_dir / f"frame_{saved_count:06d}.jpg"
        cv2.imwrite(str(frame_path), frame)
        saved_count += 1
        frame_count += 1
 
        if frame_count % max(1, max_frames // 10) == 0:
            logger.info(f"  Extracted {saved_count}/{max_frames} frames")
 
    cap.release()
 
    logger.info(f"Extracted {saved_count} frames to {frames_dir}")
    return str(frames_dir)
 
 
def remap_predictions(results, logger):
    """Remap class indices in prediction results from model's learned order to yaml order."""
    import torch
    
    remapped_count = 0
 
    for result in results:
        if result.boxes is not None and len(result.boxes) > 0:
            with torch.no_grad():
                # Clone and detach to allow modification
                data = result.boxes.data.clone().detach()
                
                # Remap class indices in the data tensor (column 5)
                for i in range(len(data)):
                    old_id = int(data[i, 5].item())  # class id is at index 5
                    new_id = MODEL_TO_YAML_REMAP.get(old_id, old_id)
                    data[i, 5] = float(new_id)
                    remapped_count += 1
                
                # Update the data tensor directly
                result.boxes.data = data
 
            # Update class names in result
            if hasattr(result, "names"):
                result.names = {i: CORRECT_CLASS_NAMES[i] for i in range(len(CORRECT_CLASS_NAMES))}
 
    if remapped_count > 0:
        logger.info(f"Remapped {remapped_count} class indices using MODEL_TO_YAML_REMAP")
 
    return results
 
 
def main() -> None:
    args = parse_args()
    logger = setup_logger("temp_inference")
 
    from ultralytics import YOLO
 
    logger.info("=" * 80)
    logger.info("TEMPORARY INFERENCE WITH CLASS REMAPPING")
    logger.info("=" * 80)
    logger.info("Remapping model's learned class order to correct yaml order:")
    for model_id, yaml_id in MODEL_TO_YAML_REMAP.items():
        logger.info(f"  Model class {model_id} -> YAML class {yaml_id} ({CORRECT_CLASS_NAMES[yaml_id]})")
    logger.info("=" * 80)
 
    model = YOLO(str(args.weights))
    logger.info(f"Running inference on: {args.source}")
 
    if args.max_frames is not None:
        logger.info(f"Processing max {args.max_frames} frames")
    else:
        logger.info("Processing all frames")
 
    # If max_frames is set and source is a video, process only first N frames
    source = str(args.source)
    if args.max_frames is not None and args.source.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        source = process_video_frames(args.source, args.max_frames, logger)
 
    logger.info("Running predictions...")
    results = model.predict(
        source=source,
        imgsz=args.img_size,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=False,  # We'll save manually after remapping
        save_txt=False,
        verbose=False,
    )
 
    logger.info("Remapping class indices...")
    results = remap_predictions(results, logger)
 
    # Now save with corrected classes
    import cv2
    
    logger.info("Saving annotated results with corrected class labels...")
    
    # Setup video writer if processing video
    video_writer = None
    output_video_path = None
    frame_width = None
    frame_height = None
    fps = None
    
    # Get video properties if source was a video
    if args.max_frames is not None and args.source.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        cap = cv2.VideoCapture(str(args.source))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        
        output_video_path = args.output / f"{args.source.stem}_annotated.mp4"
        output_video_path.parent.mkdir(parents=True, exist_ok=True)
        
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (frame_width, frame_height))
        logger.info(f"Writing video to: {output_video_path}")
    
    # Save frames and video
    for result in results:
        # Manually plot and save each result with correct class names
        annotated_frame = result.plot(conf=True, labels=True)
        
        # Save individual frame
        if result.path:
            output_path = args.output / "predictions" / Path(result.path).name
            output_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output_path), annotated_frame)
        
        # Write to video if applicable
        if video_writer is not None:
            # Resize if needed
            if annotated_frame.shape[:2] != (frame_height, frame_width):
                annotated_frame = cv2.resize(annotated_frame, (frame_width, frame_height))
            video_writer.write(annotated_frame)
    
    # Release video writer
    if video_writer is not None:
        video_writer.release()
        logger.info(f"Video saved: {output_video_path}")
 
    logger.info(f"Processed {len(results)} item(s).")
    logger.info(f"Annotated outputs saved under: {args.output / 'predictions'}")
    if output_video_path:
        logger.info(f"Annotated video saved: {output_video_path}")
    logger.info("=" * 80)
    logger.info("NOTE: This is a temporary fix. For permanent correction:")
    logger.info("  1. Update configs/traffic_dataset.yaml with the correct class order, OR")
    logger.info("  2. Retrain the model with the correct yaml")
    logger.info("=" * 80)
 
 
if __name__ == "__main__":
    main()