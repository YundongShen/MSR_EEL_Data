#!/bin/bash
#SBATCH --gpus=A100-SXM4-80GB:1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --job-name=sb_train
#SBATCH --output=/proj/test_extender/ICLR/EditBoundaryDetection/generalization_rebuild/strong_baselines/logs/%x_%j.log
# Supervised baselines (train_baselines.py). MODES (comma list) and PILOT=1 come from --export.
set -uo pipefail
P=/proj/test_extender/ICLR/EditBoundaryDetection; S=$P/generalization_rebuild/strong_baselines
cd /home/x_yushe/eel_rerun
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HOME=$P/hf_cache_baselines
echo "===== job $SLURM_JOB_ID node $(hostname) modes ${MODES} pilot ${PILOT:-0} $(date)"
for m in ${MODES//,/ }; do
  echo "===== $m $(date)"
  PYB=$P/gpu_env312/bin/python
  [ "$m" = quatrain ] && PYB=/proj/test_extender/ICLR/vllm_env/bin/python   # CodeTrans T5 tokenizer needs sentencepiece (not in gpu_env312)
  $PYB $S/train_baselines.py --mode $m ${PILOT:+--pilot} || echo "MODE $m FAILED"
done
echo "Done $(date)"
