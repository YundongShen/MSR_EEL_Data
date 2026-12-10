#!/bin/bash
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=1-00:00:00
#SBATCH --job-name=execval_test
#SBATCH --output=/proj/test_extender/ICLR/EditBoundaryDetection/exec_validation/logs/%x_%j.log
# Full run on the test split (229 issues, one generated patch each), after pilot job 18660838 passed
# (3/3 reference patches resolved in the same containers).  8 parallel workers; the reference patch is run
# whenever the generated patch is not resolved, to separate failing patches from broken environments.
# Resumable: finished issues in results/test.jsonl are skipped.
set -uo pipefail
P=/proj/test_extender/ICLR/EditBoundaryDetection; E=$P/exec_validation
for d in /scratch/local "${TMPDIR:-}" /tmp; do [ -n "$d" ] && [ -d "$d" ] && [ -w "$d" ] && { S=$d/execval_$SLURM_JOB_ID; break; }; done
mkdir -p $S/cache $S/tmp
export APPTAINER_CACHEDIR=$S/cache SINGULARITY_CACHEDIR=$S/cache APPTAINER_TMPDIR=$S/tmp HF_HOME=$E/hf_home
trap 'rm -rf $S' EXIT
echo "===== test split   job $SLURM_JOB_ID   node $(hostname)   $(date)"
$E/venv/bin/python $E/run_eval.py --split test --workers 8 --gold-check on_fail --scratch $S \
    --out $E/results/test.jsonl --logdir $E/runlogs/test
echo "===== summary"; $E/venv/bin/python $E/summarize.py $E/results/test.jsonl
echo "Done $(date)"
