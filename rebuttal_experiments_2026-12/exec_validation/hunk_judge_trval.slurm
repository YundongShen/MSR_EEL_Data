#!/bin/bash
#SBATCH --gpus=A100-SXM4-80GB:1
#SBATCH --cpus-per-task=16
#SBATCH --time=1-00:00:00
#SBATCH --job-name=hunk_judge_trval
#SBATCH --output=/proj/test_extender/ICLR/EditBoundaryDetection/exec_validation/logs/%x_%j.log
# Semantic-direction judgement of the train+val hunk-substitution variants (hunk_judge.py), Qwen2.5-Coder-32B-Instruct.
set -uo pipefail
E=/proj/test_extender/ICLR/EditBoundaryDetection/exec_validation; M=/proj/test_extender/ICLR/models
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HOME=/proj/test_extender/ICLR/EditBoundaryDetection/hf_cache_baselines
cd $E; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; echo "===== hunk judge $(date)"
/proj/test_extender/ICLR/vllm_env/bin/python hunk_judge.py --model $M/Qwen2.5-Coder-32B-Instruct --tasks $E/tasks_hunksub_trval.jsonl --out $E/results/hunk_judge_trval.jsonl
echo "Done $(date)"
