#!/bin/bash
#SBATCH --gpus=A100-SXM4-80GB:1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=/proj/test_extender/ICLR/EditBoundaryDetection/generalization_rebuild/multiseed/logs/%x_%j.log
# Check that train_old_seed.py --seed 42 reproduces the start of the original EEL run (job 17788615):
# same dataset/split/Tier-3 lines, and the logged loss and lr of steps 50..250 (loss within 0.02, lr exact).
# Exits 1 on any mismatch, so the seed jobs submitted with --dependency=afterok on this job do not start.
set -uo pipefail
P=/proj/test_extender/ICLR/EditBoundaryDetection; W=$P/generalization_rebuild; M=$W/multiseed
F=$W/ft_noformat; O=$W/submit_1cdf6f2; ORIG=$W/logs/m2_new_1cdf6f2_17788615.log
TMPD=/tmp/m2check_${SLURM_JOB_ID}; TL=$M/logs/check_seed42_train_${SLURM_JOB_ID}.log
mkdir -p $TMPD
cd /home/x_yushe/eel_rerun
export PYTHONPATH=/home/x_yushe/eel_rerun PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$P/gpu_env312/bin/python
echo "===== check seed 42 vs job 17788615   node $(hostname)   $(date) ====="
$PY $M/train_old_seed.py --seed 42 --instances $F/instances_all_1cdf6f2_oldschema.jsonl --encoder microsoft/unixcoder-base \
    --epochs 10 --batch-size 32 --tier3 $O/tier3_hunks.jsonl --pair-types req_test req_hunk orig_hunk req_orig \
    --checkpoint-dir $TMPD/ckpt > $TL 2>&1 &
TP=$!
until grep -aq 'step=250 ' $TL || ! kill -0 $TP 2>/dev/null; do sleep 15; done
kill $TP 2>/dev/null; wait $TP 2>/dev/null; rm -rf $TMPD
FAIL=0
for pat in 'Loading dataset from' 'Dataset stats:' 'Splits ' 'Encoder parameters' 'Loaded Tier-3 hard negatives'; do
  a=$(grep -a -m1 "$pat" $ORIG | sed -E 's/^[0-9:]+ //'); b=$(grep -a -m1 "$pat" $TL | sed -E 's/^[0-9:]+ //')
  if [ -n "$a" ] && [ "$a" = "$b" ]; then echo "SAME  $b"; else echo "DIFF  original: $a"; echo "      new:      $b"; FAIL=1; fi
done
for s in 50 100 150 200 250; do
  a=$(grep -a -m1 "step=$s " $ORIG | sed -E 's/.*loss=([0-9.]+) .*lr=([0-9.e+-]+) .*/\1 \2/')
  b=$(grep -a -m1 "step=$s " $TL   | sed -E 's/.*loss=([0-9.]+) .*lr=([0-9.e+-]+) .*/\1 \2/')
  ok=$(echo "$a $b" | awk 'NF==4 && $2==$4 && ($1-$3)^2 <= 0.0004 {print 1}')
  if [ "$ok" = 1 ]; then echo "SAME  step $s  original loss/lr: $a   new: $b"; else echo "DIFF  step $s  original: $a   new: $b"; FAIL=1; fi
done
[ $FAIL = 0 ] && echo "CHECK PASSED $(date)" || echo "CHECK FAILED $(date)"
exit $FAIL
