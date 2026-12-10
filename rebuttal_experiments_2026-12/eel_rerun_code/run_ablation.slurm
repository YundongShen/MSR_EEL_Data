#!/bin/bash
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --job-name=eel_rerun_abl
#SBATCH --output=/home/x_yushe/eel_rerun/logs/ablation_%j.log
set -euo pipefail
cd /home/x_yushe/eel_rerun
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi --query-gpu=name --format=csv,noheader
run () {  # tag checkpoint alpha beta gamma
  echo "===== $1  ckpt=$2  weights=$3/$4/$5 ====="
  PER_ISSUE_OUT=/home/x_yushe/eel_rerun/logs/per_issue_$1.json /proj/test_extender/ICLR/EditBoundaryDetection/gpu_env312/bin/python evaluate.py --checkpoint checkpoints/$2/best.pt --instances /proj/test_extender/ICLR/EditBoundaryDetection/old_v1/data_processed/instances_full_v1.jsonl --tier3 /proj/test_extender/ICLR/EditBoundaryDetection/old_v1/data_cache/tier3_hunks.jsonl --exp retrieval --repo-pool --score-alpha $3 --score-beta $4 --score-gamma $5
}
run req_only  exp2_req_only  1.0 0.0 0.0
run test_only exp2_test_only 0.0 1.0 0.0
run orig_only m2_abl_no_req  0.0 0.0 1.0
run wo_orig   m2_abl_no_orig 1.0 0.5 0.0
run wo_test   m2_abl_no_test 1.0 0.0 0.5
