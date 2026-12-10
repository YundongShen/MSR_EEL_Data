#!/bin/bash
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --job-name=weight_grid
#SBATCH --output=/proj/test_extender/ICLR/EditBoundaryDetection/generalization_rebuild/weight_grid/%x_%j.log
# Score-weight sensitivity of EEL (checkpoint of the EEL row, Slurm job 17788615): 52 weight combinations on the
# 1cdf6f2 test split (as ../scripts/train_m2_new.slurm evaluates it) and on the 1cdf6f2 validation split
# (as ../scripts/eval_m2new_val.slurm evaluates it).  Stops if the default weights do not reproduce the EEL row.
set -uo pipefail
P=/proj/test_extender/ICLR/EditBoundaryDetection; W=$P/generalization_rebuild; D=$W/weight_grid
CK=$P/checkpoints_submit/m2_new_1cdf6f2/best.pt; O=$W/submit_1cdf6f2
cd /home/x_yushe/eel_rerun
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY=$P/gpu_env312/bin/python
echo "===== weight grid   job $SLURM_JOB_ID   node $(hostname)   $(date)"
$PY $D/weight_grid.py --checkpoint $CK --instances $O/instances_test_oldschema.jsonl --tier3 $O/tier3_hunks.jsonl \
    --split-name test --out $D/grid_test.json || exit 1
$PY - <<EOF || { echo "CHECK FAILED: default weights do not reproduce the EEL row"; exit 1; }
import json
r = next(r for r in json.load(open("$D/grid_test.json"))["results"] if (r["alpha"], r["beta"], r["gamma"]) == (1.0, 0.5, 0.5))
want = {"ndcg_k": 0.8066, "t1_recall": 0.7622, "t2_recall": 0.7962, "psr": 0.8780}
bad = {k: (round(r[k], 4), v) for k, v in want.items() if abs(r[k] - v) > 0.00005}
print("CHECK default vs EEL row (log 17788615):", "PASSED" if not bad else f"FAILED {bad}")
raise SystemExit(1 if bad else 0)
EOF
$PY $D/weight_grid.py --checkpoint $CK --instances $W/ft_noformat/instances_val_1cdf6f2_oldschema.jsonl \
    --tier3 $O/tier3_hunks.jsonl --all-instances --split-name val --out $D/grid_val.json || exit 1
$PY $D/summarize_grid.py $D/grid_test.json $D/grid_val.json > $D/grid_summary.md && cat $D/grid_summary.md
echo "Done $(date)"
