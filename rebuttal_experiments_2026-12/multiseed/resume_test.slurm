#!/bin/bash
#SBATCH --reservation=devel
#SBATCH --qos=devel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:40:00
#SBATCH --output=/proj/test_extender/ICLR/EditBoundaryDetection/generalization_rebuild/multiseed/logs/%x_%j.log
# Troubleshooting run (devel): check that the queued seed jobs can continue from the epoch-1 checkpoint of the
# train_m2_seed_ep1.slurm job.  Runs a COPY of train_old_seed.py from a temp dir with its own AUTO_RESUME and
# STOP_AFTER_EPOCH=2 files (the queued jobs read the files next to the real script, so they are not affected),
# exactly the queued job's command, for 10 minutes, then stops.  It only reads checkpoints_submit/.../seed$SEED.
# Pass: "AUTO_RESUME:", "Resume: start_epoch=1 best_epoch=1", "RNG states restored", first step = 7850,
# lr continues the epoch-1 schedule (seed 42 log: step 7850 lr=1.95e-05), loss at the end-of-epoch-1 level.
set -uo pipefail
SEED=${SEED:-1}
P=/proj/test_extender/ICLR/EditBoundaryDetection; W=$P/generalization_rebuild; M=$W/multiseed
F=$W/ft_noformat; O=$W/submit_1cdf6f2; DEST=$P/checkpoints_submit/m2_new_1cdf6f2_seed${SEED}
T=/tmp/resume_test_${SLURM_JOB_ID}; mkdir -p $T/ckpt
cp $M/train_old_seed.py $T/; touch $T/AUTO_RESUME; echo 2 > $T/STOP_AFTER_EPOCH
cd /home/x_yushe/eel_rerun
export PYTHONPATH=/home/x_yushe/eel_rerun PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$P/gpu_env312/bin/python
echo "===== resume test seed $SEED   job $SLURM_JOB_ID   node $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader)   $(date) ====="
ls -la $DEST
echo "--- end of the epoch-1 run:"; grep -ahE "step=7[78][0-9]0 |Epoch 1 .*val_loss=|Stopping after" $M/logs/train_m2_seed${SEED}_ep1_*.log | tail -4
echo "--- resumed run (10 min):"
timeout 600 $PY $T/train_old_seed.py --seed $SEED --instances $F/instances_all_1cdf6f2_oldschema.jsonl --encoder microsoft/unixcoder-base \
    --epochs 10 --batch-size 32 --tier3 $O/tier3_hunks.jsonl --pair-types req_test req_hunk orig_hunk req_orig \
    --checkpoint-dir $T/ckpt 2>&1 | grep -aE "AUTO_RESUME|Resume|RNG|=== Epoch|step=|Error|Traceback|error" | head -30
echo "--- files written by the test (must be only in $T):"; ls -la $T/ckpt; ls -la $DEST
rm -rf $T
echo "Done $(date)"
