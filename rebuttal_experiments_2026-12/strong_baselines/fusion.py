"""EEL + Cross-Encoder combination, step 2 (CPU): score fusion, weight chosen on the validation split only.
  weighted : per issue, z-normalise each method's candidate scores, fused = (1 - w) * z(EEL) + w * z(CE);
             w in {0, 0.05, ..., 1}, chosen by validation nDCG@k (ties: higher validation PSR, then smaller w)
  RRF      : reciprocal rank fusion, 1/(60 + rank EEL) + 1/(60 + rank CE), no parameter
Pairs: EEL + Cross-Encoder of Table V (requirement + hunk), EEL + full-input Cross-Encoder (ce_full).
Test: the paper's 82-issue candidate sets (scores_eel.json etc.); paired per-issue tests (10k bootstrap, sign test) of
the fused ranking against EEL alone and against the Cross-Encoder alone.
    python fusion.py  -> stdout (saved as fusion_summary.txt)
"""
import json
import math
import random
import statistics
import sys
from pathlib import Path

S = Path(__file__).resolve().parent
sys.path.insert(0, str(S))
import common as C  # noqa: E402

K = ["ndcg_k", "t1_recall", "t2_recall", "psr"]
W = [round(0.05 * i, 2) for i in range(21)]
val, test = C.load_candidates(S / "cands_val.jsonl"), C.load_candidates()
ld = lambda f: json.load(open(S / f))["scores"]


def z(v):
    m = statistics.mean(v); s = statistics.pstdev(v) or 1.0
    return [(x - m) / s for x in v]


def ranks(v):
    o = sorted(range(len(v)), key=lambda i: -v[i]); r = [0] * len(v)
    for k, i in enumerate(o):
        r[i] = k + 1
    return r


def weighted(a, b, w):
    return {i: [(1 - w) * x + w * y for x, y in zip(z(a[i]), z(b[i]))] for i in a}


def rrf(a, b):
    return {i: [1 / (60 + x) + 1 / (60 + y) for x, y in zip(ranks(a[i]), ranks(b[i]))] for i in a}


def sign_p(w, l):
    n = w + l
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)


def paired(issues, s1, s2):
    _, p1 = C.metrics(issues, s1); _, p2 = C.metrics(issues, s2)
    p1 = {r["instance_id"]: r for r in p1}; p2 = {r["instance_id"]: r for r in p2}
    out = {}
    for k in ("ndcg_k", "psr"):
        ids = [i for i in p1 if p1[i][k] is not None and p2[i][k] is not None]
        d = [p1[i][k] - p2[i][k] for i in ids]
        w = sum(x > 1e-12 for x in d); l = sum(x < -1e-12 for x in d)
        rng = random.Random(0)
        bs = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(10000))
        out[k] = f"{sum(d) / len(d):+.3f} [{bs[250]:+.3f}, {bs[9750]:+.3f}] sign p={sign_p(w, l):.3f}"
    return out


fmt = lambda m: "  ".join(f"{m[k]:.4f}" for k in K)
for ce_name, lab in (("cross_encoder", "Cross-Encoder (Table V, requirement + hunk)"), ("ce_full", "Cross-Encoder full input (ce_full)")):
    ve, vc = ld("scores_val_eel.json"), ld(f"scores_val_{ce_name}.json")
    te, tc = ld("scores_eel.json"), ld(f"scores_{ce_name}.json")
    print(f"\n===== EEL + {lab}")
    print("            nDCG@k  T1-R    T2-R    PSR      (validation | test)")
    print(f"EEL alone   {fmt(C.metrics(val, ve)[0])} | {fmt(C.metrics(test, te)[0])}")
    print(f"CE alone    {fmt(C.metrics(val, vc)[0])} | {fmt(C.metrics(test, tc)[0])}")
    curve = []
    for w in W:
        mv = C.metrics(val, weighted(ve, vc, w))[0]; mt = C.metrics(test, weighted(te, tc, w))[0]
        curve.append((w, mv, mt))
    best = max(curve, key=lambda c: (round(c[1]["ndcg_k"], 4), round(c[1]["psr"], 4), -c[0]))
    print("weight curve (w = CE share):")
    for w, mv, mt in curve:
        print(f"  w={w:.2f}  val {fmt(mv)} | test {fmt(mt)}" + ("   <- chosen on validation" if w == best[0] else ""))
    fused = weighted(te, tc, best[0])
    print(f"CHOSEN w={best[0]:.2f}: test {fmt(best[2])}")
    print("   vs EEL alone:", paired(test, fused, te))
    print("   vs CE alone: ", paired(test, fused, tc))
    r = rrf(te, tc)
    print(f"RRF (no parameter): val {fmt(C.metrics(val, rrf(ve, vc))[0])} | test {fmt(C.metrics(test, r)[0])}")
    print("   vs EEL alone:", paired(test, r, te))
    print("   vs CE alone: ", paired(test, r, tc))
