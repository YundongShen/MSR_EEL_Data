#!/bin/bash
#SBATCH --reservation=1g.10gb
#SBATCH --qos=1g.10gb
#SBATCH --gpus=1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=31800M
#SBATCH --time=1-00:00:00
#SBATCH --job-name=hunksub_adapt_prep_trval
#SBATCH --output=/proj/test_extender/ICLR/EditBoundaryDetection/exec_validation/logs/%x_%j.log
# Train+val: mechanical adaptation of the failing informative substitutions, all three companion modes
# (hunksub_adapt.py, COMP=all -> retained -> none, each deduplicated against the earlier ones), merged into one task file
# tasks_hunksub_adapt_trval_merged.jsonl + hunksub_adapt_trval_merged_ids{0..15}.txt (variant kinds ad/ar/an stay distinct).
set -uo pipefail
E=/proj/test_extender/ICLR/EditBoundaryDetection/exec_validation; PY=$E/venv/bin/python
echo "===== adapt prep trval job $SLURM_JOB_ID node $(hostname) $(date)"
cd $E
for m in all retained none; do echo "--- COMP=$m"; COMP=$m TAG=trval NSHARD=16 $PY hunksub_adapt.py; done
$PY - <<'PY'
import json, collections
E = "/proj/test_extender/ICLR/EditBoundaryDetection/exec_validation/"
out = collections.defaultdict(list)
for f in ("tasks_hunksub_adapt_trval.jsonl", "tasks_hunksub_adapt_trval_retained.jsonl", "tasks_hunksub_adapt_trval_none.jsonl"):
    for t in map(json.loads, open(E + f)):
        out[t["instance_id"]] += t["variants"]
with open(E + "tasks_hunksub_adapt_trval_merged.jsonl", "w") as fh:
    for i, vs in out.items():
        fh.write(json.dumps({"instance_id": i, "variants": vs}) + "\n")
sh = [[] for _ in range(16)]; load = [0] * 16
for i in sorted(out, key=lambda i: -len(out[i])):
    k = load.index(min(load)); sh[k].append(i); load[k] += len(out[i])
for k, s in enumerate(sh):
    open(E + f"hunksub_adapt_trval_merged_ids{k}.txt", "w").write(",".join(s) + "\n")
print("merged adapted variants:", sum(map(len, out.values())), "issues:", len(out), "shard loads:", load)
PY
echo "Done $(date)"
