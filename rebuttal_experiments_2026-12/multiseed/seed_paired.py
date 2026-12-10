"""Seeds 1-4 (+ seed 42 = scores_eel.json) vs strong baselines, per-issue paired on the 82-issue set.
usage: python seed_paired.py ep1|best"""
import json, sys, random, math, statistics as st
S = "/proj/test_extender/ICLR/EditBoundaryDetection/generalization_rebuild/strong_baselines"
M = "/proj/test_extender/ICLR/EditBoundaryDetection/generalization_rebuild/multiseed/logs"
sys.path.insert(0, S)
from common import load_candidates, metrics
tag = sys.argv[1] if len(sys.argv) > 1 else "best"
issues = load_candidates()
def per_base(name):
    m, p = metrics(issues, json.load(open(f"{S}/scores_{name}.json"))["scores"])
    return {r["instance_id"]: r for r in p}
K = ["ndcg_k", "t1_recall", "t2_recall", "psr"]
seeds = {}
for s in (1, 2, 3, 4):
    try: seeds[s] = {r["instance_id"]: r for r in json.load(open(f"{M}/per_issue_m2_seed{s}_{tag}.json"))}
    except FileNotFoundError: pass
seeds[42] = per_base("eel")
common = set.intersection(*[set(v) for v in seeds.values()])
print(f"seeds {sorted(seeds)} | common issues {len(common)}")
for k in K:
    vals = []
    for s, p in sorted(seeds.items()):
        x = [p[i][k] for i in common if p[i][k] is not None]; vals.append(sum(x) / len(x))
    print(f"  {k:<10} " + "  ".join(f"s{s} {v:.4f}" for s, v in zip(sorted(seeds), vals)) + f"  | mean {st.mean(vals):.4f} sd {st.stdev(vals):.4f}")
def sign_p(w, l):
    n = w + l
    if n == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)
# seed-averaged EEL per issue vs each baseline
avg = {}
for i in common:
    avg[i] = {}
    for k in K:
        xs = [seeds[s][i][k] for s in seeds if seeds[s][i][k] is not None]
        avg[i][k] = sum(xs) / len(xs) if xs else None
for other in ["ce_full", "coderanker", "cross_encoder", "sc_full", "judge_full"]:
    po = per_base(other)
    print(f"== seed-averaged EEL ({len(seeds)} seeds) vs {other}")
    for k in K:
        ids = [i for i in common if avg[i][k] is not None and po.get(i, {}).get(k) is not None]
        d = [avg[i][k] - po[i][k] for i in ids]
        w = sum(x > 1e-12 for x in d); l = sum(x < -1e-12 for x in d)
        rng = random.Random(0); bs = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(10000))
        # how many single seeds beat the baseline on the mean
        ns = sum((sum(seeds[s][i][k] for i in ids) / len(ids)) > (sum(po[i][k] for i in ids) / len(ids)) for s in seeds)
        print(f"  {k:<10} n={len(ids)} diff {sum(d)/len(d):+.4f} CI [{bs[250]:+.4f}, {bs[9750]:+.4f}]  better {w}/worse {l} sign p={sign_p(w, l):.3f}  seeds above baseline {ns}/{len(seeds)}")
