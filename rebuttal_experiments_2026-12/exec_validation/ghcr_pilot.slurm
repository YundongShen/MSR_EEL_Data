#!/bin/bash
#SBATCH --reservation=1g.10gb
#SBATCH --qos=1g.10gb
#SBATCH --gpus=1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=31800M
#SBATCH --time=1-00:00:00
#SBATCH --job-name=hunksub_ghcrpilot
#SBATCH --output=/proj/test_extender/ICLR/EditBoundaryDetection/exec_validation/logs/%x_%j.log
# Pilot: 4 test-split issues re-run in the GHCR (Epoch AI) images, compared with the Docker Hub runs (ghcr_pilot_check.py).
set -uo pipefail
P=/proj/test_extender/ICLR/EditBoundaryDetection; E=$P/exec_validation
for d in /scratch/local "${TMPDIR:-}" /tmp; do [ -n "$d" ] && [ -d "$d" ] && [ -w "$d" ] && { S=$d/hunksub_$SLURM_JOB_ID; break; }; done
mkdir -p $S/cache $S/tmp; export APPTAINER_CACHEDIR=$S/cache SINGULARITY_CACHEDIR=$S/cache APPTAINER_TMPDIR=$S/tmp HF_HOME=$E/hf_home
trap 'rm -rf $S' EXIT
export IMAGE_SRC=ghcr PULL_RETRIES=40 PULL_WAIT=300
echo "===== ghcr pilot job $SLURM_JOB_ID node $(hostname) $(date)"
cd $E && $E/venv/bin/python $E/run_hunksub.py --tasks $E/tasks_hunksub.jsonl --ids $(cat $E/ghcr_pilot_ids.txt) --workers 2 --scratch $S \
    --out $E/results/hunksub_ghcrpilot.jsonl --logdir $E/runlogs/hunksub_ghcrpilot
$E/venv/bin/python $E/ghcr_pilot_check.py; rc=$?
echo "Done $(date) check rc=$rc"; exit $rc
