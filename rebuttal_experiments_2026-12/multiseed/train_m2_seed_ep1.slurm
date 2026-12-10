#!/bin/bash
#SBATCH --gpus=A100-SXM4-80GB:1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:30:00
#SBATCH --output=/proj/test_extender/ICLR/EditBoundaryDetection/generalization_rebuild/multiseed/logs/%x_%j.log
# EEL (M2) seed <N>, EPOCH 1 ONLY (2026-12-09, to get the seed results early).  Identical to train_m2_seed.slurm
# (same trainer, data, hyperparameters, 10-epoch LR schedule, A100-80GB) except:
#   * STOP_AFTER_EPOCH=1: the trainer stops after epoch 1 and copies epoch_001.pt (with LR-scheduler and RNG states)
#     to checkpoints_submit/m2_new_1cdf6f2_seed<N>/.  Epoch 1 = the epoch selected for seed 42 (job 17788615).
#   * NO_AUTO_RESUME=1: always starts from scratch.
#   * evaluation of the epoch-1 checkpoint goes to logs/per_issue_m2_seed<N>_ep1.json.
# The queued train_m2_seed.slurm job of the same seed then continues from epoch_001.pt (multiseed/AUTO_RESUME) with the
# original stopping rule, so epoch 1 is not trained twice.  Run: SEED=<N> sbatch -J m2s<N>_ep1 --export=ALL train_m2_seed_ep1.slurm
set -uo pipefail
: "${SEED:?set SEED}"
P=/proj/test_extender/ICLR/EditBoundaryDetection; W=$P/generalization_rebuild; M=$W/multiseed
F=$W/ft_noformat; O=$W/submit_1cdf6f2
TMPD=/tmp/m2seed${SEED}_${SLURM_JOB_ID}; CK=$TMPD/ckpt; DEST=$P/checkpoints_submit/m2_new_1cdf6f2_seed${SEED}
TL=$M/logs/train_m2_seed${SEED}_ep1_${SLURM_JOB_ID}.log
mkdir -p $CK $DEST
cd /home/x_yushe/eel_rerun
export PYTHONPATH=/home/x_yushe/eel_rerun PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       STOP_AFTER_EPOCH=1 NO_AUTO_RESUME=1
PY=$P/gpu_env312/bin/python
echo "===== M2 seed $SEED EPOCH 1 on 1cdf6f2   job $SLURM_JOB_ID   node $(hostname)   $(date) ====="
echo "--- inputs (sha256)"
sha256sum $F/instances_all_1cdf6f2_oldschema.jsonl $O/tier3_hunks.jsonl $O/instances_test_oldschema.jsonl \
          data/processed/splits.json train_old.py $M/train_old_seed.py evaluate.py config.py
echo "--- training log: $TL"
$PY $M/train_old_seed.py --seed $SEED --instances $F/instances_all_1cdf6f2_oldschema.jsonl --encoder microsoft/unixcoder-base \
    --epochs 10 --batch-size 32 --tier3 $O/tier3_hunks.jsonl --pair-types req_test req_hunk orig_hunk req_orig \
    --checkpoint-dir $CK > $TL 2>&1
RC=$?
echo "--- trainer exit $RC $(date)"; grep -aE 'Epoch [0-9]+ .*val_loss=|Stopping after' $TL
[ -f $CK/best.pt ] && [ -f $DEST/epoch_001.pt ] || { echo "TRAINING FAILED: missing best.pt or epoch_001.pt (see $TL)"; exit 1; }
cp $CK/best.pt $DEST/best.pt.tmp && mv $DEST/best.pt.tmp $DEST/best.pt
$PY -c "import torch;c=torch.load('$CK/best.pt',map_location='cpu',mmap=True,weights_only=False);print('best.pt: epoch',c['epoch'],'val_loss %.4f'%c['val_loss'])"
A="--instances $O/instances_test_oldschema.jsonl --tier3 $O/tier3_hunks.jsonl --exp retrieval --repo-pool"
echo "===== EVAL epoch-1 best.pt (seed $SEED) on the 1cdf6f2 test set ====="
PER_ISSUE_OUT=$M/logs/per_issue_m2_seed${SEED}_ep1.json $PY evaluate.py --checkpoint $CK/best.pt $A
rm -rf $TMPD
echo "Done $(date)"
