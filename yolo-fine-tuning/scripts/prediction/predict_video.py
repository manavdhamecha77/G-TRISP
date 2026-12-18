"""
predict_video.py
=============
Run a trained checkpoint on a single image, a directory of images, or a
video, saving annotated outputs and (optionally) raw YOLO-format label
predictions.

Usage
-----
python scripts/prediction/predict_video.py --weights runs/train/yolov12s_traffic/weights/best.pt --source videos/156-Batliboi-Char-Rasta-PTZ-1.mp4 --conf 0.25 --max-frames 200 --output runs/inference/exp
python scripts/prediction/predict_video.py --weights runs/train/yolov12s_traffic/weights/yolov12s_bmd45.pt --source videos/156-Batliboi-Char-Rasta-PTZ-1.mp4 --conf 0.25 --max-frames 200 --output runs/inference/exp-5
"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_utils import setup_logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run inference with a trained YOLOv12 checkpoint.")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True, help="Image, directory, or video path")
    p.add_argument("--img-size", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--save-txt", action="store_true", help="Also save raw YOLO-format predictions as .txt")
    p.add_argument("--max-frames", type=int, default=None, help="Max number of frames to process from video (None = all frames)")
    p.add_argument("--output", type=Path, default=Path("runs/inference/exp"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logger = setup_logger("inference")

    from ultralytics import YOLO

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

    results = model.predict(
        source=source,
        imgsz=args.img_size,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=True,
        save_txt=args.save_txt,
        save_conf=args.save_txt,
        project=str(args.output.parent),
        name=args.output.name,
        exist_ok=True,
    )

    logger.info(f"Processed {len(results)} item(s).")
    logger.info(f"Annotated outputs saved under: {args.output.parent / args.output.name}")


def process_video_frames(video_path: Path, max_frames: int, logger) -> str:
    """Extract first N frames from video and return directory path for inference."""
    import cv2
    import tempfile
    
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


if __name__ == "__main__":
    main()