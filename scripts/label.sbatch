#!/bin/bash
# SLURM array job: label a dataset directory with one GPU per copy (materials that already have labels are skipped,
# so the job can simply be submitted again after an interruption).
#   mkdir -p logs && sbatch --array=0-7%8 scripts/label.sbatch DATASET_DIR     # 8 copies, at most 8 at once
#   sbatch scripts/label.sbatch DATASET_DIR                                   # a single copy
# Edit the lines marked EDIT for your cluster.
#SBATCH --job-name=neurfock-label
#SBATCH --partition=gpu            # EDIT
#SBATCH --account=your-account     # EDIT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --output=logs/label-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"  # repository root (submit from the repository root)
source /path/to/venv/bin/activate  # EDIT: python environment with the requirements installed
DATASET=$(realpath "$1")
# copy i of n takes every n-th material
python -m data.label --dataset "$DATASET" --shard "${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1}" --device cuda
