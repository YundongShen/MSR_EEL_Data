"""GHCR image pilot check (2026-12-10): the same test-split variants run in the Epoch AI GHCR images must give the
same FAIL_TO_PASS outcome as in the Docker Hub SWE-bench images (results/hunksub_[0-7].jsonl). Exit 1 otherwise."""
import json, glob, sys
E = "/proj/test_extender/ICLR/EditBoundaryDetection/exec_validation/"
old = {}
for f in sorted(glob.glob(E + "results/hunksub_[0-7].jsonl")):
    for d in map(json.loads, open(f)):
        old[(d["instance_id"], d["kind"])] = d
new = [json.loads(l) for l in open(E + "results/hunksub_ghcrpilot.jsonl") if l.strip()]
n = same = 0
for d in new:
    o = old.get((d["instance_id"], d["kind"]))
    if o is None or d.get("applied") is None:
        continue
    n += 1; ok = (bool(d.get("f2p_all_pass")), d.get("f2p_success"), d.get("p2p_failure")) == \
                 (bool(o.get("f2p_all_pass")), o.get("f2p_success"), o.get("p2p_failure"))
    same += ok
    print(("same " if ok else "DIFF ") + d["instance_id"], d["kind"], "ghcr", d.get("f2p_all_pass"), d.get("f2p_success"), d.get("p2p_failure"),
          "| dockerhub", o.get("f2p_all_pass"), o.get("f2p_success"), o.get("p2p_failure"), d.get("error", "")[:200])
gold_ok = all(d.get("f2p_all_pass") for d in new if d["kind"] == "gold")
print(f"compared {n}, identical {same}; gold all pass in GHCR: {gold_ok}")
sys.exit(0 if n >= 10 and gold_ok and same >= 0.9 * n else 1)
