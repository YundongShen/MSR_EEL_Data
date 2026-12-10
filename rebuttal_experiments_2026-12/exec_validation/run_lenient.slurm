#!/bin/bash
#SBATCH --reservation=1g.10gb
#SBATCH --qos=1g.10gb
#SBATCH --gpus=1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=31800M
#SBATCH --time=1-00:00:00
#SBATCH --output=/proj/test_extender/ICLR/EditBoundaryDetection/exec_validation/logs/%x_%j.log
# Lenient re-run (2026-12-10): the 13 test-split patches with stray "=======" separator lines, cleaned by
# prepare_lenient.py, run exactly like run_test_shard.slurm (same images, eval script and grading).  Gold runs are not
# repeated (results/test.jsonl has them).  K=0 also saves the SWE-bench Verified instance ids (verified_ids.txt).
set -uo pipefail
P=/proj/test_extender/ICLR/EditBoundaryDetection; E=$P/exec_validation
for d in /scratch/local "${TMPDIR:-}" /tmp; do [ -n "$d" ] && [ -d "$d" ] && [ -w "$d" ] && { S=$d/execval_$SLURM_JOB_ID; break; }; done
mkdir -p $S/cache $S/tmp
export APPTAINER_CACHEDIR=$S/cache SINGULARITY_CACHEDIR=$S/cache APPTAINER_TMPDIR=$S/tmp HF_HOME=$E/hf_home
trap 'rm -rf $S' EXIT
echo "===== lenient shard $K   job $SLURM_JOB_ID   node $(hostname)   $(date)"
if [ "$K" = 0 ] && [ ! -s $E/verified_ids.txt ]; then
  $E/venv/bin/python -c "
from datasets import load_dataset
ids = sorted(load_dataset('princeton-nlp/SWE-bench_Verified', split='test')['instance_id'])
open('$E/verified_ids.txt', 'w').write('\n'.join(ids) + '\n'); print('SWE-bench Verified ids:', len(ids))
" || echo "VERIFIED DOWNLOAD FAILED"
fi
# VARIANT=lenient (default: separators removed, prepare_lenient.py) or lenient_extract (lenient_extract.py)
V=${VARIANT:-lenient}
$E/venv/bin/python $E/run_eval.py --tasks $E/tasks_$V.jsonl --ids $(cat $E/${V}_ids$K.txt) --workers 2 \
    --gold-check never --scratch $S --out $E/results/test_$V$K.jsonl --logdir $E/runlogs/test_$V
echo "Done $(date)"
