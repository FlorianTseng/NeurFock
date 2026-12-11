#!/bin/bash
# SLURM copy of scripts/train.sh:
#   mkdir -p logs && sbatch scripts/train.sbatch DATASET_DIR/train-config.json
# Edit the lines marked EDIT for your cluster. No time limit is requested on purpose (a full run takes days).
#SBATCH --job-name=neurfock-train
#SBATCH --partition=gpu            # EDIT
#SBATCH --account=your-account     # EDIT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1               # 4 GPUs also work together (then ask for 128 cores)
#SBATCH --output=logs/train-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"  # repository root (submit from the repository root)
source /path/to/venv/bin/activate  # EDIT: python environment with the requirements installed
bash scripts/train.sh "$@"
