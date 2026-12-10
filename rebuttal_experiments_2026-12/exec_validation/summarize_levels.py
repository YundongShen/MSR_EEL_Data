"""Graded execution results for the test-split generated patches (2026-12-10), strict -> lenient, from the run logs.

Denominator: test issues whose environment works = all 229 minus those where the reference patch also fails in the same
container (an issue without a usable patch counts as not passing, as in SWE-bench).  Patch variants of the same Haiku
answer: strict = released patch (results/test.jsonl); sep = stray "=======" lines removed (prepare_lenient.py,
results/test_lenient[0-9].jsonl); lx = lenient re-extraction (lenient_extract.py, results/test_lenient_extract*.jsonl).
Levels:
  L0  resolved, strict patch (official SWE-bench criterion: every FAIL_TO_PASS and PASS_TO_PASS test passes)
  L1a resolved, separators removed
  L1b resolved, lenient extraction
  L1c resolved by the strict or the lenient extraction (upper bound over the two parsings of the same answer)
  L2  all FAIL_TO_PASS tests pass (PASS_TO_PASS regressions ignored), best variant
  L3  at least one FAIL_TO_PASS test passes (partial fix), best variant
  L4  L2, or the only failures are tests calling an API the issue never names (heuristic: an error like "unexpected
      keyword argument 'X'" / "has no attribute 'X'" / "cannot import name 'X'" / "name 'X' is not defined" where X is
      added by the reference patch and appears neither in the issue text nor in the generated patch)
Also test-level FAIL_TO_PASS / PASS_TO_PASS pass rates and the SWE-bench Verified subset (verified_ids.txt).
    python summarize_levels.py
"""
import json
import re
from pathlib import Path

E = Path(__file__).resolve().parent
hf = {json.loads(l)["instance_id"]: json.loads(l) for l in open(E / "swebench_test_hf.jsonl")}


def load(pattern):
    out = {}
    for f in sorted(E.glob(pattern)):
        for l in open(f):
            r = json.loads(l)
            if r.get("kind") == "model":
                out[r["instance_id"]] = r
    return out


rows = [json.loads(l) for l in open(E / "results/test.jsonl")]
strict = {r["instance_id"]: r for r in rows if r.get("kind") == "model"}
gold = {r["instance_id"]: r for r in rows if r.get("kind") == "gold"}
var = {"strict": strict, "sep": load("results/test_lenient[0-9].jsonl"), "lx": load("results/test_lenient_extract[0-9].jsonl")}
logdir = {"strict": "test", "sep": "test_lenient", "lx": "test_lenient_extract"}
verified = set(open(E / "verified_ids.txt").read().split()) if (E / "verified_ids.txt").exists() else None
ERR = [r"unexpected keyword argument '(\w+)'", r"has no attribute '(\w+)'", r"cannot import name '(\w+)'",
       r"name '(\w+)' is not defined"]


def row(v, iid):
    return var[v].get(iid) or strict[iid]  # a variant was only run where its patch differs from the strict one


def added(patch):
    return "\n".join(l[1:] for l in patch.split("\n") if l.startswith("+") and not l.startswith("+++"))


def api_mismatch(iid, v):
    d = logdir[v] if iid in var[v] else "test"
    p = E / f"runlogs/{d}/{iid}.model.test_output.txt"
    if not p.exists():
        return []
    out = p.read_text(errors="replace")
    g = added(hf[iid]["patch"])
    issue = hf[iid]["problem_statement"] + (hf[iid].get("hints_text") or "")
    mine = added((E / f"runlogs/{d}/{iid}.model.diff").read_text(errors="replace"))
    names = set()
    for pat in ERR:
        for x in re.findall(pat, out):
            w = rf"\b{re.escape(x)}\b"
            if re.search(w, g) and not re.search(w, issue) and not re.search(w, mine):
                names.add(x)
    return sorted(names)


env_bad = {i for i, r in strict.items() if not r.get("resolved") and i in gold and not gold[i].get("resolved")}
ids = sorted(i for i in strict if i not in env_bad)
n = len(ids)
pct = lambda s, d: f"{len(s)}/{d} = {len(s) / d:.1%}" if d else "-"
res = lambda v: {i for i in ids if row(v, i).get("resolved")}
L0, L1a, L1b = res("strict"), res("sep"), res("lx")
L1c = L0 | L1b
best = {}
for i in ids:  # best variant per issue: resolved > F2P all pass > more F2P passing
    best[i] = max(("strict", "sep", "lx"), key=lambda v: (bool(row(v, i).get("resolved")), bool(row(v, i).get("f2p_all_pass")),
                                                         row(v, i).get("f2p_success") or 0))
L2 = {i for i in ids if row(best[i], i).get("f2p_all_pass")}
L3 = {i for i in ids if (row(best[i], i).get("f2p_success") or 0) > 0}
mism = {i: api_mismatch(i, best[i]) for i in ids if i not in L2 and row(best[i], i).get("applied")}
L4 = L2 | {i for i, v in mism.items() if v}
nonempty = sum(1 for i in ids if strict[i].get("error") != "empty_patch")
print(f"test issues 229, environment problem {len(env_bad)} -> denominator {n} "
      f"(strict patch non-empty: {nonempty}; lenient runs present: sep {len(var['sep'])}, lx {len(var['lx'])})")
print("L0  resolved, strict patch (official)        ", pct(L0, n), "| over non-empty strict patches:", pct(L0, nonempty))
print("L1a resolved, separators removed             ", pct(L1a, n))
print("L1b resolved, lenient extraction             ", pct(L1b, n))
print("L1c resolved, strict or lenient (upper bound)", pct(L1c, n))
print("L2  all FAIL_TO_PASS pass                    ", pct(L2, n))
print("L3  >=1 FAIL_TO_PASS passes                  ", pct(L3, n))
print("L4  L2 or reference-API-only failures        ", pct(L4, n))
src = lambda i: row(best[i], i)
fs = sum(src(i).get("f2p_success") or 0 for i in ids); ff = sum(src(i).get("f2p_failure") or 0 for i in ids)
ps = sum(src(i).get("p2p_success") or 0 for i in ids); pf = sum(src(i).get("p2p_failure") or 0 for i in ids)
print(f"test level (best variant, issues with a run): FAIL_TO_PASS tests passing {fs}/{fs + ff} = {fs / (fs + ff):.1%} | "
      f"PASS_TO_PASS tests still passing {ps}/{ps + pf} = {ps / (ps + pf):.1%}")
if verified is not None:
    V = {i for i in ids if i in verified}
    print(f"SWE-bench Verified subset ({len(V)} issues): L0 {pct(L0 & V, len(V))} | L1c {pct(L1c & V, len(V))} | "
          f"L2 {pct(L2 & V, len(V))} | L3 {pct(L3 & V, len(V))}")
print("\nnewly resolved by a lenient variant:", sorted((L1a | L1b) - L0))
print("L4 additions (issue: API names the tests call that only the reference patch adds):")
for i, v in sorted(mism.items()):
    if v:
        print(" ", i, v)
