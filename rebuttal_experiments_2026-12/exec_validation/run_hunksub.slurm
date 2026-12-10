#!/bin/bash
#SBATCH --reservation=1g.10gb
#SBATCH --qos=1g.10gb
#SBATCH --gpus=1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=31800M
#SBATCH --time=1-00:00:00
#SBATCH --output=/proj/test_extender/ICLR/EditBoundaryDetection/exec_validation/logs/%x_%j.log
# Hunk-substitution check (hunksub_prepare.py / run_hunksub.py), shard K of 8 (IDS=<file> overrides, OUT=<name>).
# CPU-only work; a MIG slice is the smallest GPU allocation Berzelius allows.
set -uo pipefail
P=/proj/test_extender/ICLR/EditBoundaryDetection; E=$P/exec_validation
for d in /scratch/local "${TMPDIR:-}" /tmp; do [ -n "$d" ] && [ -d "$d" ] && [ -w "$d" ] && { S=$d/hunksub_$SLURM_JOB_ID; break; }; done
mkdir -p $S/cache $S/tmp
export APPTAINER_CACHEDIR=$S/cache SINGULARITY_CACHEDIR=$S/cache APPTAINER_TMPDIR=$S/tmp HF_HOME=$E/hf_home
trap 'rm -rf $S' EXIT
IDS=${IDS:-$E/hunksub_ids$K.txt}; OUT=${OUT:-hunksub_$K}
echo "===== hunksub $OUT   job $SLURM_JOB_ID   node $(hostname)   $(date)"
cd $E && $E/venv/bin/python $E/run_hunksub.py --tasks ${TASKS:-$E/tasks_hunksub.jsonl} --ids $(cat $IDS) --workers 2 --scratch $S \
    --out $E/results/$OUT.jsonl --logdir $E/runlogs/hunksub
echo "Done $(date)"
