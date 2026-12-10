#!/bin/bash
#SBATCH --reservation=1g.10gb
#SBATCH --qos=1g.10gb
#SBATCH --gpus=1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=31800M
#SBATCH --time=1-00:00:00
#SBATCH --job-name=execval_shard
#SBATCH --output=/proj/test_extender/ICLR/EditBoundaryDetection/exec_validation/logs/%x_%j.log
# Test split in 4 shards on MIG slices (the work is CPU-only; a MIG slice is the smallest GPU allocation Berzelius allows).
# Same command as run_test.slurm except the instance list (shard<K>_ids.txt) and 2 workers per slice. Resumable per shard.
set -uo pipefail
P=/proj/test_extender/ICLR/EditBoundaryDetection; E=$P/exec_validation
for d in /scratch/local "${TMPDIR:-}" /tmp; do [ -n "$d" ] && [ -d "$d" ] && [ -w "$d" ] && { S=$d/execval_$SLURM_JOB_ID; break; }; done
mkdir -p $S/cache $S/tmp
export APPTAINER_CACHEDIR=$S/cache SINGULARITY_CACHEDIR=$S/cache APPTAINER_TMPDIR=$S/tmp HF_HOME=$E/hf_home
trap 'rm -rf $S' EXIT
echo "===== test shard $K   job $SLURM_JOB_ID   node $(hostname)   $(date)   scratch $S ($(df -h --output=avail $S | tail -1) free)"
$E/venv/bin/python $E/run_eval.py --ids $(cat $E/shard${K}_ids.txt) --workers 2 --gold-check on_fail --scratch $S \
    --out $E/results/test_shard$K.jsonl --logdir $E/runlogs/test
echo "Done $(date)"
