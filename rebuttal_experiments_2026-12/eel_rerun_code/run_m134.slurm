#!/bin/bash
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --job-name=eel_rerun_m134
#SBATCH --output=/home/x_yushe/eel_rerun/logs/m134_%j.log
set -euo pipefail
cd /home/x_yushe/eel_rerun
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for m in m1 m3 m4; do
  echo "===== $m ====="
  PER_ISSUE_OUT=/home/x_yushe/eel_rerun/logs/per_issue_$m.json /proj/test_extender/ICLR/EditBoundaryDetection/gpu_env312/bin/python evaluate.py --checkpoint checkpoints/$m/best.pt --instances /proj/test_extender/ICLR/EditBoundaryDetection/old_v1/data_processed/instances_full_v1.jsonl --tier3 /proj/test_extender/ICLR/EditBoundaryDetection/old_v1/data_cache/tier3_hunks.jsonl --exp retrieval --repo-pool
done
