# Traffic YOLOv12 — BMD-45 Fine-Tuning Pipeline

A complete, reproducible pipeline for fine-tuning BMD-45 pretrained YOLOv12-S
and YOLOv12-X models on a custom 7-class traffic-surveillance dataset.

```
yolo-fine-tuning/
  configs/          # model and dataset configuration
  scripts/
    dataset/        # split and verify
    training/       # fine-tune and inspect checkpoints
    evaluation/     # evaluate and benchmark
    prediction/     # video inference
    yolo_utils.py   # shared helpers
  slurm/            # cluster jobs
  weights/          # local pretrained checkpoints
  dataset/          # local train, validation, and test splits
  runs/             # generated outputs
  requirements.txt
```

---

## 1. Class mapping (BMD-45 -> custom 7-class taxonomy)

| BMD-45 class     | Target class    |
|-------------------|------------------|
| Hatchback          | Car              |
| Sedan               | Car              |
| SUV                  | Car              |
| MUV                   | Car              |
| Van                     | Car              |
| Truck                    | HCV              |
| TempoTraveller            | HCV              |
| Bus                         | Bus              |
| MiniBus                      | Bus              |
| Three-wheeler                  | Three-wheeler    |
| Two-wheeler                       | Two-wheeler      |
| Bicycle                             | Two-wheeler      |
| LCV                                    | LCV              |
| *(none — new class)*                     | Pedestrian       |

This mapping lives in `scripts/yolo_utils.py` (`BMD45_TO_TARGET`) and is used by
`benchmark_checkpoints.py` to fairly compare the original 13-class pretrained model
against the fine-tuned 7-class model (see §6). It is **not** needed for
training itself — your dataset is already annotated directly in the 7-class
scheme, and Ultralytics automatically rebuilds the detection head to `nc=7`
while keeping the pretrained backbone/neck weights.

---

## 2. Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Place your pretrained checkpoints:
#   weights/yolov12s_bmd45.pt
#   weights/yolov12x_bmd45.pt

# Place your raw annotated dataset (flat images/ + labels/) at ../Dataset/
```

---

## 3. Dataset preparation

### 3.1 Split into train/val/test (80/10/10)

```bash
python scripts/dataset/split_dataset.py --source ../Dataset --output dataset --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 --seed 42
```

### 3.2 Verify integrity

```bash
python scripts/dataset/verify_dataset.py --root dataset --num-classes 7
```

Checks performed: missing/orphan labels, invalid class ids, non-normalized
or malformed boxes, corrupted lines, duplicate annotation lines, empty
label files.

---

## 4. Training

### 4.1 Sanity check (1 epoch, local/Colab)

```bash
python scripts/training/train_yolo.py --model weights/yolov12s_bmd45.pt --config configs/train_yolov12_s.yaml --epochs 1
```

### 4.2 Full training (HPC)

```bash
python scripts/training/train_yolo.py --model weights/yolov12x_bmd45.pt --config configs/train_yolov12_x.yaml --epochs 100
```

Only `--epochs` changes between the sanity check and the full run — no other
code or config edits are required. All other hyperparameters (batch size,
image size, optimizer, LR schedule, warmup, patience, workers, AMP,
deterministic seed, output dir) live in `configs/train_yolov12_s.yaml` /
`configs/train_yolov12_x.yaml` and can be overridden individually via CLI flags.

### 4.3 Resume

```bash
python scripts/training/train_yolo.py --model runs/train/yolov12s_traffic/weights/last.pt --config configs/train_yolov12_s.yaml --resume
```

Early stopping is controlled by `patience` in the config. `best.pt` and
`last.pt` are saved automatically every run.

### 4.4 HPC (SLURM)

```bash
mkdir -p slurm-logs
sbatch slurm/train_yolov12_s.sh
sbatch slurm/train_yolov12_x.sh
```

Edit the `#SBATCH` directives (GPUs, CPUs, RAM, time, log paths) at the top
of each script for your cluster, or set `EPOCHS=100 sbatch slurm/train_yolov12_s.sh`
to override epoch count without editing the file.

---

## 5. Evaluation

```bash
python scripts/evaluation/evaluate_checkpoint.py --weights runs/train/yolov12s_traffic/weights/best.pt --data configs/traffic_dataset.yaml --split test --output runs/eval/yolov12s_traffic
```

Produces, under `runs/eval/yolov12s_traffic/`:

* `evaluation_summary.json` — precision, recall, F1, AP50, AP75, AP50:95,
  per-class AP, FPS/latency, parameter count, GFLOPs, GPU memory, and a
  plain-English interpretation (see §7).
* Ultralytics-native plots: `confusion_matrix.png`, `PR_curve.png`,
  `P_curve.png`, `R_curve.png`, `F1_curve.png`, `results.png`, `labels.jpg`,
  `labels_correlogram.jpg`.
* `predictions/` — annotated qualitative prediction images.
* `false_positives/`, `false_negatives/` — annotated images highlighting FP
  (red) and FN (blue) boxes based on IoU matching against ground truth.

---

## 6. Benchmark: original BMD-45 vs fine-tuned

```bash
python scripts/evaluation/benchmark_checkpoints.py --original weights/yolov12s_bmd45.pt --finetuned runs/train/yolov12s_traffic/weights/best.pt --data configs/traffic_dataset.yaml --split test --output runs/benchmark/yolov12s_comparison.csv
```

Produces a CSV + console table comparing Precision, Recall, F1, AP50, AP75,
AP50:95, FPS, Latency, and parameter count. Because the original model
predicts the 13-class BMD-45 taxonomy while your test set uses the 7-class
taxonomy, the script remaps the original model's predictions into the
7-class space via the semantic mapping in §1 before scoring — otherwise the
comparison would not be apples-to-apples. Note the log message in the script
output: original-model AP values use a simplified IoU-matching approximation
(the class taxonomies don't line up for Ultralytics' native `val()`),
so treat them as directionally indicative rather than bit-exact.

---

## 7. Interpreting the metrics

**Precision vs Recall**

* High Precision, Low Recall → model is conservative. Only predicts when
  confident. Misses many vehicles/pedestrians (false negatives).
* High Recall, Low Precision → model finds most objects but produces many
  false alarms (false positives).
* High Precision AND High Recall → best overall detector.

**AP thresholds**

* High AP50 → good detection at a loose IoU threshold (object presence is
  being found).
* Large gap between AP50 and AP50:95 → boxes are being detected but
  localization is poor (loose/misaligned boxes).
* High AP75 → bounding boxes are accurately localized.
* High AP50 + High AP75 + High AP50:95 → excellent detector overall.

**Diagnosing where the model is weak**

| AP50 | AP75 relative to AP50 | Diagnosis                                              |
|------|-----------------------|---------------------------------------------------------|
| High | High                    | Good at both classification and localization             |
| High | Low                      | Good at classification/detection, weak at localization    |
| Low  | High (relatively)         | Weak overall detection, but localization is comparatively precise when it does fire |
| Low  | Low                        | Weak at both — needs more data, epochs, or model capacity  |

`evaluate_checkpoint.py` computes this diagnosis automatically and writes it to
`evaluation_summary.json` under `"interpretation"`.

---

## 8. Extending the pipeline

* Add new classes: update `configs/traffic_dataset.yaml` (`nc`, `names`) and re-split /
  re-verify the dataset; the head is rebuilt automatically on the next
  training run.
* Add new model sizes: drop a new checkpoint into `weights/` and create a
  matching `configs/train_yolov12_<size>.yaml`.
* Add new experiments: use `--project` / `--name` overrides in `train_yolo.py` to
  keep `runs/train/<name>/` outputs organized per experiment.
