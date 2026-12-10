#!/bin/bash
#SBATCH --gpus=A100-SXM4-80GB:1
#SBATCH --cpus-per-task=16
#SBATCH --time=1-12:00:00
#SBATCH --output=/proj/test_extender/ICLR/EditBoundaryDetection/generalization_rebuild/multiseed/logs/%x_%j.log
# EEL (M2) with another random seed.  Same as ../scripts/train_m2_new.slurm (Slurm job 17788615 = EEL row of the
# tables: best.pt epoch 1, nDCG@k .8066, PSR .8780) except:
#   * train_old_seed.py = ~/eel_rerun/train_old.py + --seed (sets cfg.train.seed -> random/numpy/torch seeds).
#     Training data, Tier-3 file, split file, cwd, PYTHONHASHSEED=42 and all hyperparameters are unchanged.
#   * Stopping: same 10-epoch LR schedule; stop once val_loss has not improved for 2 epochs.  The original run
#     stopped after epoch 3 with best = epoch 1, i.e. the same rule.  best.pt = lowest val_loss (train_old.py).
#   * best.pt is evaluated on the 1cdf6f2 test set with the original evaluate.py command.
#   sbatch -J m2_seed<N> --export=ALL,SEED=<N> train_m2_seed.slurm
set -uo pipefail
: "${SEED:?set SEED via --export=ALL,SEED=<N>}"
P=/proj/test_extender/ICLR/EditBoundaryDetection; W=$P/generalization_rebuild; M=$W/multiseed
F=$W/ft_noformat; O=$W/submit_1cdf6f2
TMPD=/tmp/m2seed${SEED}_${SLURM_JOB_ID}; CK=$TMPD/ckpt; DEST=$P/checkpoints_submit/m2_new_1cdf6f2_seed${SEED}
TL=$M/logs/train_m2_seed${SEED}_${SLURM_JOB_ID}.log
mkdir -p $CK $DEST
cd /home/x_yushe/eel_rerun
export PYTHONPATH=/home/x_yushe/eel_rerun PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$P/gpu_env312/bin/python
echo "===== M2 seed $SEED on 1cdf6f2   job $SLURM_JOB_ID   node $(hostname)   $(date) ====="
echo "--- inputs (sha256)"
sha256sum $F/instances_all_1cdf6f2_oldschema.jsonl $O/tier3_hunks.jsonl $O/instances_test_oldschema.jsonl \
          data/processed/splits.json train_old.py $M/train_old_seed.py evaluate.py config.py
echo "--- diff train_old.py train_old_seed.py"; diff train_old.py $M/train_old_seed.py
echo "--- training log: $TL"

$PY $M/train_old_seed.py --seed $SEED --instances $F/instances_all_1cdf6f2_oldschema.jsonl --encoder microsoft/unixcoder-base \
    --epochs 10 --batch-size 32 --tier3 $O/tier3_hunks.jsonl --pair-types req_test req_hunk orig_hunk req_orig \
    --checkpoint-dir $CK > $TL 2>&1 &
TP=$!
while kill -0 $TP 2>/dev/null; do
  [ -f $CK/best.pt ] && { [ ! -f $DEST/best.pt ] || [ $CK/best.pt -nt $DEST/best.pt ]; } \
      && cp $CK/best.pt $DEST/best.pt.tmp && mv $DEST/best.pt.tmp $DEST/best.pt
  read CUR BEST <<< "$(grep -aE 'Epoch [0-9]+ .*val_loss=' $TL | sed -E 's/.*Epoch ([0-9]+) .*val_loss=([0-9.]+).*/\1 \2/' \
      | awk 'BEGIN{b=1e30;be=0;c=0} {if ($2+0 < b) {b=$2+0; be=$1}; c=$1} END{print c+0, be+0}')"
  if [ "$CUR" -gt 0 ] && [ $((CUR - BEST)) -ge 2 ] && [ -f $CK/epoch_$(printf %03d $CUR).pt ]; then
    sleep 60
    echo "val_loss not improved for 2 epochs (best epoch $BEST, last epoch $CUR): stopping training $(date)"
    kill $TP; break
  fi
  sleep 120
done
wait $TP 2>/dev/null
echo "--- per-epoch losses"; grep -aE 'Epoch [0-9]+ .*val_loss=' $TL
[ -f $CK/best.pt ] || { echo "TRAINING FAILED: no checkpoint (see $TL)"; exit 1; }
cp $CK/best.pt $DEST/best.pt.tmp && mv $DEST/best.pt.tmp $DEST/best.pt
$PY -c "import torch;c=torch.load('$CK/best.pt',map_location='cpu',mmap=True,weights_only=False);print('best.pt: epoch',c['epoch'],'val_loss %.4f'%c['val_loss'])"
A="--instances $O/instances_test_oldschema.jsonl --tier3 $O/tier3_hunks.jsonl --exp retrieval --repo-pool"
echo "===== EVAL best.pt (seed $SEED) on the 1cdf6f2 test set ====="
PER_ISSUE_OUT=$M/logs/per_issue_m2_seed${SEED}_best.json $PY evaluate.py --checkpoint $CK/best.pt $A
rm -rf $TMPD
echo "Done $(date)"
