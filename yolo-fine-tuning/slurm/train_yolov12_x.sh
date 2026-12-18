#!/bin/bash
#SBATCH --job-name=yolov12x_traffic
#SBATCH --partition=gpu
#SBATCH --gres=shard:10
#SBATCH --cpus-per-task=16        # CPUs
#SBATCH --mem=64G                 # RAM
#SBATCH --output=slurm-logs/yolov12x_%j.out   # stdout log
#SBATCH --error=slurm-logs/yolov12x_%j.err    # stderr log

# --------------------------------------------------------------------------
# SLURM job: fine-tune YOLOv12-X (BMD-45 pretrained) on the 7-class traffic
# dataset. Adjust the #SBATCH directives above for your cluster's resource
# limits and partition names.
# --------------------------------------------------------------------------

set -euo pipefail

mkdir -p slurm-logs

echo "Job started on $(hostname) at $(date)"
echo "Allocated GPUs: ${CUDA_VISIBLE_DEVICES:-none}"

# --- Environment setup  ---
# module load cuda/12.1
# module load python/3.10
# source venv/bin/activate

cd "${SLURM_SUBMIT_DIR}"

python scripts/training/train_yolo.py --model weights/yolov12x_bmd45.pt --config configs/train_yolov12_x.yaml --epochs "${EPOCHS:-100}" --device "${CUDA_VISIBLE_DEVICES:-0,1}"

echo "Job finished at $(date)"
