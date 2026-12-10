#!/bin/bash
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --job-name=sb_prep
#SBATCH --output=/proj/test_extender/ICLR/EditBoundaryDetection/generalization_rebuild/strong_baselines/logs/%x_%j.log
# Step 1 of the additional baselines: candidate sets (= paper EEL row), EEL self-check, Table V baselines + CodeSage on the same sets.
set -uo pipefail
P=/proj/test_extender/ICLR/EditBoundaryDetection; S=$P/generalization_rebuild/strong_baselines
cd /home/x_yushe/eel_rerun
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=$P/hf_cache_baselines PYTHONPATH=$P/generalization_rebuild/pylibs_bm25
echo "===== job $SLURM_JOB_ID node $(hostname) $(date)"
$P/gpu_env312/bin/python $S/prep_eval.py ${ONLY:+--only $ONLY}
echo "Done $(date)"
