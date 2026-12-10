#!/bin/bash
# Train NeurFock on the GPUs of this machine.
#   bash scripts/train.sh DATASET_DIR/train-config.json [GPUS]
# GPUS defaults to the number of GPUs visible here (1-4 GPUs share one run). Logs and weights go to the run
# directory named in the config (runs/<run_name>/ unless run_dir is set there).
set -euo pipefail
cd "$(dirname "$0")/.."                       # repository root
CONFIG=$(realpath "$1")
GPUS="${2:-$(($(nvidia-smi -L | wc -l)))}"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -m torch.distributed.run --standalone --nproc_per_node="$GPUS" -m nf_e3.train_ddp --config "$CONFIG" --device cuda
