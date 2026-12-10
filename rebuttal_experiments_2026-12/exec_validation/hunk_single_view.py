"""Single-hunk view (2026-12-10, user: judge each retained generated hunk on its own; F2P lenient, plus P2P).
Unit: one retained generated hunk (T1/T2) substituted into the reference patch (rest of the reference patch unchanged).
  F2P levels (informative locations = removing the maintainer's hunk there makes F2P fail):
    strict    target tests all pass again (as written or after mechanical adaptation)          [= H1]
    >=1 flip  at least one target test passes again
    judged    tests pass, or the judge says same / partly same fix direction (A/B)             [= H2(A/B)]
    lenient+  >=1 flip, or judged A/B, or the failure is only format / naming / interface
  P2P (no regression): the substituted run, as written, fails no more PASS_TO_PASS tests than the reference patch run
    of the same issue; also the P2P test-level pass rate of the substituted runs vs the reference runs.
Reuses the data assembly of hunk_lenient_level.py.    python hunk_single_view.py  -> results/hunk_single_view.txt
"""
ES = "/proj/test_extender/ICLR/EditBoundaryDetection/exec_validation"
exec(open(ES + "/hunk_lenient_level.py").read().split("def show(")[0])
for k in keyed:
    s = keyed[k]; u = row[k]; g = gold[k[0]]
    sf, ss = s.get("p2p_failure"), s.get("p2p_success")
    u["p2p_ran"] = sf is not None and ss is not None
    u["p2p_ok"] = u["p2p_ran"] and sf <= (g.get("p2p_failure") or 0)
    u["p2p_s"], u["p2p_n"] = (ss or 0), (ss or 0) + (sf or 0)
    u["g_s"], u["g_n"] = (g.get("p2p_success") or 0), (g.get("p2p_success") or 0) + (g.get("p2p_failure") or 0)
for k in inf_keys:
    u = row[k]; u["lplus"] = u["flip"] or u["h2b"] or u["iface"]
allu = [row[k] for k in keyed]; inf = [row[k] for k in inf_keys]; nin = [u for u in allu if not u["informative"]]
pct = lambda xs, key: f"{sum(bool(x[key]) for x in xs)}/{len(xs)} = {sum(bool(x[key]) for x in xs)/len(xs):.1%}"
print(f"F2P, informative locations (n={len(inf)}):")
for name, key in [("strict (target tests all pass)", "h1"), (">=1 target test passes", "flip"),
                  ("lenient (pass, or format/naming failure AND judged A/B)", "L_judged"),
                  ("judged (pass, or judged A/B)", "h2b"), ("lenient+ (>=1 flip, or judged A/B, or format/naming failure)", "lplus")]:
    print(f"  {name:<64} {pct(inf, key)}")
iss = collections.defaultdict(list)
for u in inf: iss[u["iid"]].append(u)
print(f"  by issue ({len(iss)}), >=1 hunk OK: strict {sum(any(u['h1'] for u in v) for v in iss.values())/len(iss):.1%} | "
      f"judged {sum(any(u['h2b'] for u in v) for v in iss.values())/len(iss):.1%} | lenient+ {sum(any(u['lplus'] for u in v) for v in iss.values())/len(iss):.1%}")
print(f"F2P, locations the tests do not need (n={len(nin)}): F2P still all pass as written {pct(nin, 'h0')} | judged A/B {sum(u['judge'] in ('A','B') for u in nin)}/{len(nin)}")
for name, xs in [("all substituted hunks", allu), ("informative", inf), ("not needed by tests", nin)]:
    ran = [u for u in xs if u["p2p_ran"]]
    print(f"P2P, {name}: run {len(ran)}/{len(xs)} | no new P2P failure vs reference patch {pct(ran, 'p2p_ok')} | "
          f"P2P tests passing {sum(u['p2p_s'] for u in ran)}/{sum(u['p2p_n'] for u in ran)} = {sum(u['p2p_s'] for u in ran)/max(1,sum(u['p2p_n'] for u in ran)):.1%} "
          f"(reference patch on the same runs {sum(u['g_s'] for u in ran)/max(1,sum(u['g_n'] for u in ran)):.1%})")
both = [u for u in inf if u["p2p_ran"]]
for name, key in [("strict", "h1"), ("judged", "h2b"), ("lenient+", "lplus")]:
    print(f"F2P {name} AND no new P2P failure (informative, run): {sum(u[key] and u['p2p_ok'] for u in both)}/{len(both)} = {sum(u[key] and u['p2p_ok'] for u in both)/len(both):.1%}")
print("===== P2P fair = no more P2P failures than the reference patch OR its ablation (a break that removing the maintainer hunk already causes is not the hunk's); lenient = fair, or the failure is format/naming/interface")
def cause_of(k):
    try: out = open(f"{ES}/runlogs/hunksub/{k[0]}.{k[1]}.test_output.txt", errors="replace").read()
    except FileNotFoundError: return "none"
    seg = out.split("+ git checkout", 1)[-1]
    for name, pat in IFACE:
        if re.search(pat, seg): return name
    return "none"
for k in keyed:
    s = keyed[k]; u = row[k]; a = abl[(k[0], s["ablation"])]; g = gold[k[0]]
    if not u["p2p_ran"]: u["p2p_fair"] = u["p2p_len"] = None; continue
    base = max(g.get("p2p_failure") or 0, a.get("p2p_failure") or 0)
    u["p2p_fair"] = s["p2p_failure"] <= base
    c = cause_of(k)
    u["p2p_len"] = u["p2p_fair"] or c.split(":")[0] in ("format", "naming", "interface")
for k in inf_keys:
    u = row[k]; u["flipAB"] = u["flip"] or u["h2b"]
allu = [row[k] for k in keyed]; inf = [row[k] for k in inf_keys]; nin = [u for u in allu if not u["informative"]]
P = lambda xs, f: f"{sum(1 for x in xs if f(x))}/{len(xs)} = {sum(1 for x in xs if f(x))/len(xs):.1%}"
print("F2P informative: >=1 flip or judged A/B", P(inf, lambda u: u["flipAB"]))
for name, xs in [("all", allu), ("informative", inf), ("not needed", nin)]:
    ran = [u for u in xs if u["p2p_ran"]]
    print(f"P2P {name}: strict(vs reference) {P(ran, lambda u: u['p2p_ok'])} | fair(vs reference or ablation) {P(ran, lambda u: u['p2p_fair'])} | lenient(fair or format/naming failure) {P(ran, lambda u: u['p2p_len'])}")
ran = [u for u in inf if u["p2p_ran"]]
for fn, fk in [("strict", "h1"), ("lenient", "L_judged"), ("judged", "h2b")]:
    for pn, pk in [("p2p fair", "p2p_fair"), ("p2p lenient", "p2p_len")]:
        print(f"F2P {fn} AND {pn}: {P(ran, lambda u: u[fk] and u[pk])}")
