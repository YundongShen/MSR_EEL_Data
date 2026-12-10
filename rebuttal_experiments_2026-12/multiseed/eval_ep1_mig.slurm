#!/bin/bash
#SBATCH --reservation=1g.10gb
#SBATCH --qos=1g.10gb
#SBATCH --gpus=1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=31800M
#SBATCH --time=1-00:00:00
#SBATCH --output=/proj/test_extender/ICLR/EditBoundaryDetection/generalization_rebuild/multiseed/logs/%x_%j.log
# Early result: evaluate the epoch-1 best.pt of a running seed job (copied to checkpoints_submit/... by its watcher)
# with the original evaluate.py command, on a MIG slice.  The seed job evaluates its final best.pt itself.
set -uo pipefail
: "${SEED:?}"
P=/proj/test_extender/ICLR/EditBoundaryDetection; W=$P/generalization_rebuild; M=$W/multiseed; O=$W/submit_1cdf6f2
T=/tmp/ep1eval_${SLURM_JOB_ID}; mkdir -p $T; cp $P/checkpoints_submit/m2_new_1cdf6f2_seed${SEED}/best.pt $T/best.pt
cd /home/x_yushe/eel_rerun
export PYTHONPATH=/home/x_yushe/eel_rerun PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY=$P/gpu_env312/bin/python
$PY -c "import torch;c=torch.load('$T/best.pt',map_location='cpu',mmap=True,weights_only=False);print('seed $SEED best.pt: epoch',c['epoch'],'val_loss %.4f'%c['val_loss'])"
PER_ISSUE_OUT=$M/logs/per_issue_m2_seed${SEED}_ep1.json $PY evaluate.py --checkpoint $T/best.pt \
    --instances $O/instances_test_oldschema.jsonl --tier3 $O/tier3_hunks.jsonl --exp retrieval --repo-pool
rm -rf $T; echo "Done $(date)"
