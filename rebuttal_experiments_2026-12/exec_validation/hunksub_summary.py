"""Hunk-level answer to "how many generated patches pass the FAIL_TO_PASS tests" (2026-12-10), from
results/hunksub_[0-7].jsonl (substitution), results/hunksub_adapt*_*.jsonl (mechanical adaptation, all companion
modes of hunksub_adapt.py; each hunk is joined to the run of its adapted patch through hunksub_adapt_map*.jsonl, since
identical patches are run once) and results/hunk_judge.jsonl (judged semantic direction).

Unit: a retained generated hunk (T1/T2) of a test-split issue, substituted into the reference patch.
  informative  = its ablation (reference patch minus the same reference hunks) fails FAIL_TO_PASS, i.e. the tests need
                 that location; for the others the tests cannot tell (reported separately).
  H0  FAIL_TO_PASS passes with the hunk substituted as written
  H1  H0, or it passes after mechanical adaptation in any companion mode (companions / imports / renaming; logic untouched)
  >=1 flip  at least one FAIL_TO_PASS test that fails without the location passes with the hunk (as written or adapted):
            the hunk/adapted run has more passing FAIL_TO_PASS tests than the ablation (counts suffice: more passes
            means at least one test passes there and fails in the ablation)
  H2  H1, or the judge says "same fix direction" (A) -- judged, not tested; A-or-B also shown
Shown overall, by tier, by sample (0 = the run whose full patch is released, 1-5 = extra samples), and without the
hunks that copy the reference hunk verbatim.  Judge check: its labels against the test outcome on informative hunks.
    python hunksub_summary.py
"""
import json
from collections import Counter
from pathlib import Path

E = Path(__file__).resolve().parent
rows = [json.loads(l) for f in sorted(E.glob("results/hunksub_[0-7].jsonl")) for l in open(f) if l.strip()]
import hashlib
md5 = lambda t: hashlib.md5(t.encode()).hexdigest()
run = {}  # (iid, adapted kind) -> run row
for f in sorted(E.glob("results/hunksub_adapt*_*.jsonl")):
    for r in (json.loads(l) for l in open(f) if l.strip()):
        if r["kind"][:2] in ("ad", "ar", "an"):
            run[(r["instance_id"], r["kind"])] = r
by_patch = {}  # (iid, patch md5) -> run row of that patch
for f in sorted(E.glob("tasks_hunksub_adapt*.jsonl")):
    for t in map(json.loads, open(f)):
        for v in t["variants"]:
            if (t["instance_id"], v["kind"]) in run:
                by_patch[(t["instance_id"], md5(v["patch"]))] = run[(t["instance_id"], v["kind"])]
adapt, astep = {}, {}  # (iid, sub kind) -> [run rows of its adapted patches]; (iid, adapted kind) -> steps
for f in sorted(E.glob("hunksub_adapt_map*.jsonl")):
    for m in map(json.loads, open(f)):
        r = by_patch.get((m["instance_id"], m["patch_md5"]))
        if r is not None:
            adapt.setdefault((m["instance_id"], m["sub"]), []).append(r)
            astep.setdefault((m["instance_id"], r["kind"]), m["steps"])
judge = {(r["instance_id"], r["kind"]): r for r in map(json.loads, open(E / "results/hunk_judge.jsonl"))} \
    if (E / "results/hunk_judge.jsonl").exists() else {}
abl = {(r["instance_id"], r["kind"]): r for r in rows if r["kind"].startswith("abl")}
gold = {r["instance_id"]: r for r in rows if r["kind"] == "gold"}
subs = [r for r in rows if r["kind"].startswith("sub")]

U = []
for s in subs:
    a = abl.get((s["instance_id"], s.get("ablation")))
    if a is None or not gold.get(s["instance_id"], {}).get("f2p_all_pass"):
        continue  # ablation not run yet / reference patch itself fails here
    key = (s["instance_id"], s["kind"])
    j = judge.get(key, {})
    ads = adapt.get(key, [])
    h0 = bool(s.get("f2p_all_pass"))
    h1 = h0 or any(r.get("f2p_all_pass") for r in ads)
    win = next((r for r in ads if r.get("f2p_all_pass")), None)
    a0 = a.get("f2p_success") or 0
    flip = max([s.get("f2p_success") or 0] + [r.get("f2p_success") or 0 for r in ads]) > a0
    U.append({"tier": s["tier"], "sample": s["sample"], "verbatim": s["verbatim_gold"],
              "informative": not a.get("f2p_all_pass"), "h0": h0, "h1": h1, "res0": bool(s.get("resolved")),
              "flip": h1 or flip, "iid": s["instance_id"], "loc": (s["instance_id"], s["ablation"]),
              "adapt_steps": astep.get((s["instance_id"], win["kind"])) if win else None, "judge": j.get("label"),
              "h2": h1 or j.get("label") == "A", "h2b": h1 or j.get("label") in ("A", "B")})


def line(name, xs):
    n = len(xs)
    if not n:
        return f"{name:<38} n=0"
    f = lambda k: f"{sum(x[k] for x in xs) / n:6.1%}"
    return (f"{name:<38} n={n:<4} H0 {f('h0')}  H1 {f('h1')}  >=1 flip {f('flip')}  H2(A) {f('h2')}  H2(A/B) {f('h2b')}"
            f"   [resolved as written {f('res0')}]")


inf = [u for u in U if u["informative"]]
print(f"substituted hunks with ablation + reference run: {len(U)} of {len(subs)} | informative {len(inf)} | "
      f"location not needed by the tests {len(U) - len(inf)} | hunks with adapted runs {len(adapt)} "
      f"({len({(r['instance_id'], r['kind']) for v in adapt.values() for r in v})} distinct adapted runs) | judged {len(judge)}")
print("\nInformative locations (the tests need the maintainers' change there):")
print(line("all", inf))
print(line("  without verbatim copies", [u for u in inf if not u["verbatim"]]))
for t in (1, 2):
    print(line(f"  tier {t}", [u for u in inf if u["tier"] == t]))
print(line("  sample 0 (released run)", [u for u in inf if u["sample"] == 0]))
print(line("  samples 1-5", [u for u in inf if u["sample"] != 0]))
print(line("  verbatim copies only", [u for u in inf if u["verbatim"]]))
locs, iss = {}, {}
for u in inf:
    locs.setdefault(u["loc"], []).append(u); iss.setdefault(u["iid"], []).append(u)
anyp = lambda g, k: sum(any(u[k] for u in v) for v in g.values()) / len(g)
print(f"\nBy reference location ({len(locs)}; several samples may edit the same one), any sample's hunk:  "
      f"H0 {anyp(locs, 'h0'):.1%}  H1 {anyp(locs, 'h1'):.1%}  >=1 flip {anyp(locs, 'flip'):.1%}  H2(A) {anyp(locs, 'h2'):.1%}")
print(f"By issue ({len(iss)}), at least one retained hunk:  "
      f"H0 {anyp(iss, 'h0'):.1%}  H1 {anyp(iss, 'h1'):.1%}  >=1 flip {anyp(iss, 'flip'):.1%}  H2(A) {anyp(iss, 'h2'):.1%}")
nin = [u for u in U if not u["informative"]]
print(f"\nLocations the tests do not need ({len(nin)}): judged A {sum(u['judge'] == 'A' for u in nin)}, "
      f"A/B {sum(u['judge'] in ('A', 'B') for u in nin)}")
jj = [u for u in inf if u["judge"]]
if jj:
    c = Counter((u["h1"], u["judge"]) for u in jj)
    print("\nJudge check on informative hunks (test outcome H1 x judge label):")
    for h in (True, False):
        tot = sum(c[(h, l)] for l in "ABC")
        print(f"  tests {'pass' if h else 'fail'} ({tot}): " + "  ".join(f"{l} {c[(h, l)]} ({c[(h, l)] / tot:.0%})" for l in "ABC"))
    vb = Counter(u["judge"] for u in U if u["verbatim"])
    print(f"  verbatim copies of the reference hunk: {dict(vb)}")
steps = Counter(s.split()[0] for u in inf if u["adapt_steps"] and u["h1"] and not u["h0"] for s in u["adapt_steps"])
print("\nadaptation steps in the hunks that pass only after adaptation:", dict(steps))
