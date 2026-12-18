# Traffic Detection

Internship archive for building a seven-class traffic dataset from surveillance video, fine-tuning BMD-45 YOLOv12-S/X, and running inference with RT-DETRv2 and DAMO-YOLO.

| Folder | Contents |
| --- | --- |
| [`annotation-pipeline/`](annotation-pipeline/) | YOLO pre-annotation, CVAT review clips, YOLO export, and earlier experiments |
| [`yolo-fine-tuning/`](yolo-fine-tuning/) | Dataset preparation, training, evaluation, benchmarking, video prediction, and Slurm jobs |
| [`detector-inference/`](detector-inference/) | RT-DETRv2 and DAMO-YOLO inference scripts, configs, and a video notebook |

Supply the dataset, videos, and model checkpoints locally. The source dataset layout is `dataset/images/` and `dataset/labels/`. Source data, generated splits, checkpoints, and run outputs are excluded from Git.

## 1. Annotate traffic footage

Install `ultralytics` and `opencv-python`, and put FFmpeg on PATH. The AVI conversion helpers also use `ffmpeg-python`.

1. Place source videos in `annotation-pipeline/pre-annotation/videos/` and YOLO checkpoints in `annotation-pipeline/pre-annotation/models/`. Run [`generate_cvat_annotations.py`](annotation-pipeline/pre-annotation/generate_cvat_annotations.py) to sample frames and generate initial bounding boxes in CVAT XML.
2. Run [`review_cvat_clip.py`](annotation-pipeline/pre-annotation/review_cvat_clip.py) in forward mode. Upload the generated review video and XML to a CVAT video task. Review the sampled frames as independent shapes and retain the frame mapping JSON.
3. Save the corrected CVAT export in `annotation-pipeline/pre-annotation/results/clips/`. Run the same script in reverse mode to restore the original video frame numbers.
4. Put the original video, sampled-frame list, and corrected XML in `videos/`, `frames/`, and `xml/` under `annotation-pipeline/yolo-export/`. Run [`export_yolo_dataset.py`](annotation-pipeline/yolo-export/export_yolo_dataset.py) to produce images, matching YOLO labels, and visual previews.

## 2. Fine-tune BMD-45 YOLOv12

Run from the repository root. Place `yolov12s_bmd45.pt` in `yolo-fine-tuning/weights/` before training.

```bash
cd yolo-fine-tuning
python -m pip install -r requirements.txt
python scripts/dataset/split_dataset.py --source ../dataset --output dataset
python scripts/dataset/verify_dataset.py --root dataset --num-classes 7
python scripts/training/train_yolo.py --model weights/yolov12s_bmd45.pt --config configs/train_yolov12_s.yaml --epochs 1
```

The one-epoch run checks the setup. Omit `--epochs 1` to use the configured schedule. For YOLOv12-X, use `weights/yolov12x_bmd45.pt` and `configs/train_yolov12_x.yaml`. Both use [`traffic_dataset.yaml`](yolo-fine-tuning/configs/traffic_dataset.yaml), which defines the class order as Car, Bus, HCV, LCV, Two-wheeler, Three-wheeler, and Pedestrian.

[`evaluate_checkpoint.py`](yolo-fine-tuning/scripts/evaluation/evaluate_checkpoint.py) scores a checkpoint on the held-out split. [`benchmark_checkpoints.py`](yolo-fine-tuning/scripts/evaluation/benchmark_checkpoints.py) maps pretrained BMD-45 predictions into the seven target classes for comparison with the fine-tuned model. See the [training guide](yolo-fine-tuning/README.md) for evaluation commands and Slurm jobs.

## 3. Run detector inference

From `detector-inference/`, install `requirements.txt`. For RT-DETRv2, place the [upstream RT-DETR checkout](https://github.com/lyuwenyu/RT-DETR) at `rt-detr-source/`. The original experiments used revision `a21d516`.

```bash
python rt-detr/run_image_inference.py -c configs/rtdetrv2_s_uvh26.yaml -r weights/UVH-26-MV-RT-DETRv2-S.pth -f inputs/image.jpg
```

Use `--im-dir` for batch inference. For DAMO-YOLO, install the [upstream package](https://github.com/tinyvision/DAMO-YOLO), then run [`damo-yolo/run_image_inference.py`](detector-inference/damo-yolo/run_image_inference.py) with a matching checkpoint and config, an image directory, and an output JSON path.
