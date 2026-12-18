#!/bin/bash
#SBATCH --job-name=yolov12s_traffic
#SBATCH --partition=gpu
#SBATCH --gres=shard:10
#SBATCH --cpus-per-task=8         # CPUs
#SBATCH --mem=64G                 # RAM
#SBATCH --output=slurm-logs/yolov12s_%j.out   # stdout log
#SBATCH --error=slurm-logs/yolov12s_%j.err    # stderr log

# --------------------------------------------------------------------------
# SLURM job: fine-tune YOLOv12-S (BMD-45 pretrained) on the 7-class traffic
# dataset. Adjust the #SBATCH directives above for your cluster's resource
# limits and partition names.
# --------------------------------------------------------------------------

set -euo pipefail

mkdir -p slurm-logs

echo "Job started on $(hostname) at $(date)"
echo "Allocated GPUs: ${CUDA_VISIBLE_DEVICES:-none}"

# --- Environment setup (edit for your cluster) ---
# module load cuda/12.1
# module load python/3.10
# source venv/bin/activate

cd "${SLURM_SUBMIT_DIR}"

python scripts/training/train_yolo.py --model weights/yolov12s_bmd45.pt --config configs/train_yolov12_s.yaml --epochs "${EPOCHS:-100}" --device "${CUDA_VISIBLE_DEVICES:-0}"

echo "Job finished at $(date)"
