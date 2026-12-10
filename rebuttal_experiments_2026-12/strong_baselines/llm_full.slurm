#!/bin/bash
#SBATCH --gpus=A100-SXM4-80GB:1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --job-name=sb_llm_full
#SBATCH --output=/proj/test_extender/ICLR/EditBoundaryDetection/generalization_rebuild/strong_baselines/logs/%x_%j.log
# Full LLM baselines on all 82 test issues / 4012 candidates (pilots 18661627, 18661466, 18661652 passed on 1 GPU).
set -uo pipefail
S=/proj/test_extender/ICLR/EditBoundaryDetection/generalization_rebuild/strong_baselines; M=/proj/test_extender/ICLR/models
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HOME=/proj/test_extender/ICLR/EditBoundaryDetection/hf_cache_baselines
PY=/proj/test_extender/ICLR/vllm_env/bin/python
cd $S; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "===== Qwen2.5-Coder-32B-Instruct judge_req,judge_full,sc_full $(date)"
$PY llm_scorers.py --model $M/Qwen2.5-Coder-32B-Instruct --modes judge_req,judge_full,sc_full --tp 1 --max-model-len 12288 || echo "PART qwen FAILED"
echo "===== SWE-Gym OpenHands-32B-Verifier $(date)"
$PY llm_scorers.py --model $M/OpenHands-32B-Verifier --modes verifier --tp 1 --max-model-len 12288 || echo "PART verifier FAILED"
echo "===== LLM4PatchCorrect, Qwen2.5-Coder-7B base $(date)"
$PY llm_scorers.py --model $M/Qwen2.5-Coder-7B --modes llm4pc --tp 1 --max-model-len 8192 || echo "PART llm4pc FAILED"
echo "Done $(date)"
