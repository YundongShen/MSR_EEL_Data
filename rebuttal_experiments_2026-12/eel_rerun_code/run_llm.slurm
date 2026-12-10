#!/bin/bash
#SBATCH --gpus=A100-SXM4-80GB:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --job-name=eel_llm_judge
#SBATCH --output=/home/x_yushe/eel_rerun/logs/baseline_qwen32b_%j.log
set -euo pipefail
cd /home/x_yushe/eel_rerun
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name --format=csv,noheader
/proj/test_extender/ICLR/EditBoundaryDetection/gpu_env312/bin/python baseline_llm.py --model /proj/test_extender/ICLR/models/Qwen2.5-Coder-32B-Instruct --instances /proj/test_extender/ICLR/EditBoundaryDetection/old_v1/data_processed/instances_full_v1.jsonl --tier3 /proj/test_extender/ICLR/EditBoundaryDetection/old_v1/data_cache/tier3_hunks.jsonl --output logs/baseline_qwen32b.json --scores-out logs/baseline_qwen32b_scores.json
