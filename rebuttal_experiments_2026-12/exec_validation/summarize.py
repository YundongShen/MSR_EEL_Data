"""Summarise run_eval.py results for the generated patches (one per issue).

Groups by provenance of the patch's changed lines:
  same_as_genuine  = changed (+/-) lines identical to the genuine Haiku output of 2026-05-12
  differs          = changed lines differ from the genuine output
  no_genuine       = the genuine run produced no patch for this issue
Issues whose reference patch also fails in the same container (environment problem) are counted separately and left
out of the rates.  Empty patches are counted as "no patch".
    python summarize.py results/test.jsonl
"""
import json
import sys
from collections import defaultdict

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
model = {r["instance_id"]: r for r in rows if r.get("kind") == "model"}
gold = {r["instance_id"]: r for r in rows if r.get("kind") == "gold"}
GROUP = {True: "same_as_genuine", False: "differs", None: "no_genuine"}

groups = defaultdict(list)
for r in model.values():
    groups["all"].append(r)
    groups[GROUP[r.get("genuine_same_changes")]].append(r)

print(f"{'group':<16}{'issues':>7}{'no patch':>9}{'run err':>8}{'env bad':>8}{'valid':>6}"
      f"{'applied':>16}{'F2P all pass':>16}{'resolved':>16}")
for name in ("all", "same_as_genuine", "differs", "no_genuine"):
    rs = groups.get(name, [])
    if not rs:
        continue
    empty = [r for r in rs if r.get("error") == "empty_patch"]
    err = [r for r in rs if r.get("error") and r.get("error") != "empty_patch"]
    bad = [r for r in rs if not r.get("error") and gold.get(r["instance_id"]) is not None
           and not gold[r["instance_id"]].get("resolved")]
    ok = [r for r in rs if not r.get("error") and r not in bad]
    n = len(ok)
    pct = lambda x: f"{x}/{n} ({100 * x / n:.1f}%)" if n else "-"
    print(f"{name:<16}{len(rs):>7}{len(empty):>9}{len(err):>8}{len(bad):>8}{n:>6}"
          f"{pct(sum(bool(r.get('applied')) for r in ok)):>16}"
          f"{pct(sum(bool(r.get('f2p_all_pass')) for r in ok)):>16}"
          f"{pct(sum(bool(r.get('resolved')) for r in ok)):>16}")
partial = [r for r in model.values() if r.get("f2p_success") and r.get("f2p_failure")]
print(f"F2P partly passing (some but not all F2P tests): {len(partial)}")
print(f"gold runs: {len(gold)}, gold resolved: {sum(bool(g.get('resolved')) for g in gold.values())}")
for r in model.values():
    if r.get("error") and r.get("error") != "empty_patch":
        print("RUN ERROR", r["instance_id"], str(r["error"])[:300].replace("\n", " | "))
