#!/bin/bash
#SBATCH --gpus=A100-SXM4-80GB:2
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --job-name=sb_llm_pilot
#SBATCH --output=/proj/test_extender/ICLR/EditBoundaryDetection/generalization_rebuild/strong_baselines/logs/%x_%j.log
# Pilot of the LLM baselines on the first 2 test issues: checks prompts/parsing and measures throughput before the full runs.
set -uo pipefail
S=/proj/test_extender/ICLR/EditBoundaryDetection/generalization_rebuild/strong_baselines; M=/proj/test_extender/ICLR/models
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HOME=/proj/test_extender/ICLR/EditBoundaryDetection/hf_cache_baselines
PY=/proj/test_extender/ICLR/vllm_env/bin/python
cd $S; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[[ ",${PARTS:-qwen,verifier,llm4pc}," == *",qwen,"* ]] && { echo "===== Qwen2.5-Coder-32B-Instruct judge_req,judge_full,sc_full $(date)"; $PY llm_scorers.py --model $M/Qwen2.5-Coder-32B-Instruct --modes judge_req,judge_full,sc_full --tp ${TP:-2} --limit ${LIMIT:-2} --tag pilot --max-model-len ${MAXLEN:-16384}; }
[[ ",${PARTS:-qwen,verifier,llm4pc}," == *",verifier,"* ]] && { echo "===== SWE-Gym OpenHands-32B-Verifier $(date)"; $PY llm_scorers.py --model $M/OpenHands-32B-Verifier --modes verifier --tp ${TP:-2} --limit ${LIMIT:-2} --tag pilot --max-model-len ${MAXLEN:-16384}; }
[[ ",${PARTS:-qwen,verifier,llm4pc}," == *",llm4pc,"* ]] && { echo "===== LLM4PatchCorrect, Qwen2.5-Coder-7B base $(date)"; $PY llm_scorers.py --model $M/Qwen2.5-Coder-7B --modes llm4pc --tp 1 --limit ${LIMIT:-2} --tag pilot --max-model-len 8192; }
echo "Done $(date)"
