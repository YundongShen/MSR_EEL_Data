#!/bin/bash
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --job-name=execval_pilot
#SBATCH --output=/proj/test_extender/ICLR/EditBoundaryDetection/exec_validation/logs/%x_%j.log
# Feasibility check only (the full run is submitted separately, after this has been reviewed):
#   network from the compute node, Docker Hub pull limit, swebench install, task list + provenance flags,
#   then 3 test issues (django / sympy / scikit-learn) with the generated AND the reference patch.
set -uo pipefail
P=/proj/test_extender/ICLR/EditBoundaryDetection; E=$P/exec_validation
for d in /scratch/local "${TMPDIR:-}" /tmp; do [ -n "$d" ] && [ -d "$d" ] && [ -w "$d" ] && { S=$d/execval_$SLURM_JOB_ID; break; }; done
mkdir -p $S/cache $S/tmp $E/results $E/runlogs
export APPTAINER_CACHEDIR=$S/cache SINGULARITY_CACHEDIR=$S/cache APPTAINER_TMPDIR=$S/tmp HF_HOME=$E/hf_home PIP_CACHE_DIR=$S/pip
trap 'rm -rf $S' EXIT
echo "===== pilot   job $SLURM_JOB_ID   node $(hostname)   $(date)"; echo "scratch $S"; df -h $S | tail -1; nproc; free -g | head -2
echo "--- network from compute node"
for u in https://pypi.org/simple/swebench/ https://huggingface.co/api/datasets/princeton-nlp/SWE-bench https://auth.docker.io/token; do
  curl -s -o /dev/null --max-time 20 -w "%{http_code}  $u\n" $u; done
TOKEN=$(curl -s --max-time 20 "https://auth.docker.io/token?service=registry.docker.io&scope=repository:ratelimitpreview/test:pull" | $P/gpu_env312/bin/python -c 'import sys,json;print(json.load(sys.stdin)["token"])')
curl -s --max-time 20 --head -H "Authorization: Bearer $TOKEN" https://registry-1.docker.io/v2/ratelimitpreview/test/manifests/latest | grep -i -E '^ratelimit|ratelimit-source'
echo "--- venv + swebench"
# swebench 5.x needs datasets that ship image/eval_script fields; 4.x builds the eval script from repo+version
# (MAP_REPO_VERSION_TO_SPECS), which is what princeton-nlp/SWE-bench needs.
[ -x $E/venv/bin/python ] || { $P/gpu_env312/bin/python -m venv $E/venv && $E/venv/bin/pip install -q --upgrade pip; }
$E/venv/bin/pip install -q --upgrade 'swebench>=4,<5'
$E/venv/bin/python -c "import swebench; from swebench.harness.test_spec.test_spec import make_test_spec; from swebench.harness.grading import get_eval_report; print('swebench', swebench.__version__)" \
    || { echo "SWEBENCH INSTALL FAILED"; exit 1; }
echo "--- prepare tasks"
$E/venv/bin/python $E/prepare.py || { echo "PREPARE FAILED"; exit 1; }
IDS=$($E/venv/bin/python -c "
import json
t=[json.loads(l) for l in open('$E/tasks_all.jsonl')]
pick=[]
for repo in ('django/django','sympy/sympy','scikit-learn/scikit-learn'):
    c=[x for x in t if x['split']=='test' and x['repo']==repo and x['in_swebench'] and x['model_patch'].strip()]
    if c: pick.append(c[0]['instance_id'])
print(','.join(pick))")
echo "--- pilot ids: $IDS"
$E/venv/bin/python $E/run_eval.py --ids "$IDS" --workers 3 --gold-check always --scratch $S \
    --out $E/results/pilot_$SLURM_JOB_ID.jsonl --logdir $E/runlogs/pilot_$SLURM_JOB_ID
echo "--- pilot summary"; $E/venv/bin/python $E/summarize.py $E/results/pilot_$SLURM_JOB_ID.jsonl
echo "--- per-run results"; cat $E/results/pilot_$SLURM_JOB_ID.jsonl
echo "Done $(date)"
