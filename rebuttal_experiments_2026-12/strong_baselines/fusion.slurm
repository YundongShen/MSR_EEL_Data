#!/bin/bash
#SBATCH --reservation=1g.10gb
#SBATCH --qos=1g.10gb
#SBATCH --gpus=1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=31800M
#SBATCH --time=24:00:00
#SBATCH --job-name=sb_fusion
#SBATCH --output=/proj/test_extender/ICLR/EditBoundaryDetection/generalization_rebuild/strong_baselines/logs/%x_%j.log
# EEL + Cross-Encoder combination, step 2: fusion curve, validation-selected weight, RRF, paired tests (fusion.py).
set -uo pipefail
P=/proj/test_extender/ICLR/EditBoundaryDetection; S=$P/generalization_rebuild/strong_baselines
cd /home/x_yushe/eel_rerun
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=$P/hf_cache_baselines PYTHONPATH=$P/generalization_rebuild/pylibs_bm25
echo "===== job $SLURM_JOB_ID node $(hostname) $(date)"
cd $S && $P/gpu_env312/bin/python fusion.py > $S/fusion_summary.txt; cat $S/fusion_summary.txt
echo "Done $(date)"
