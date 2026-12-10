"""Tables for the weight grid: nDCG@k and PSR over beta x gamma (alpha = 1) on test and validation, the alpha = 0
rows, and the weights selected on validation (max nDCG@k; ties -> higher PSR) with their test metrics.
    python summarize_grid.py grid_test.json grid_val.json > grid_summary.md
"""
import json
import sys

test, val = (json.load(open(p)) for p in sys.argv[1:3])
key = lambda r: (r["alpha"], r["beta"], r["gamma"])
T = {key(r): r for r in test["results"]}
V = {key(r): r for r in val["results"]}
G = sorted({r["beta"] for r in test["results"] if r["alpha"] == 1.0})


def matrix(D, metric, title):
    print(f"\n### {title}: {metric} (alpha = 1; rows beta = TEST weight, columns gamma = ORIG weight; * = default 1/0.5/0.5)\n")
    print("| beta \\ gamma | " + " | ".join(f"{g:g}" for g in G) + " |")
    print("|---" * (len(G) + 1) + "|")
    for b in G:
        cells = []
        for g in G:
            v = D[(1.0, b, g)][metric]
            cells.append(f"{v:.3f}" + ("*" if (b, g) == (0.5, 0.5) else ""))
        print(f"| {b:g} | " + " | ".join(cells) + " |")


def row(r):
    return (f"| {r['alpha']:g} / {r['beta']:g} / {r['gamma']:g} | {r['ndcg_k']:.3f} | {r['t1_recall']:.3f} | "
            f"{r['t2_recall']:.3f} | {r['psr']:.3f} |")


d = T[(1.0, 0.5, 0.5)]
print(f"# EEL score-weight sensitivity\n\nTest split: {d['n']} issues (T1-Recall on {d['n_t1']}, T2-Recall on {d['n_t2']}); "
      f"validation split: {V[(1.0, 0.5, 0.5)]['n']} issues.  Same EEL checkpoint for every row.")
for D, name in ((T, "Test"), (V, "Validation")):
    matrix(D, "ndcg_k", name)
    matrix(D, "psr", name)
hdr = "| alpha / beta / gamma | nDCG@k | T1-Recall | T2-Recall | PSR |\n|---|---|---|---|---|"
print("\n### Test, selected rows\n\n" + hdr)
for c in [(1.0, 0.5, 0.5), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.5, 0.0), (1.0, 0.0, 0.5),
          (0.0, 1.0, 1.0), (1.0, 1.0, 1.0)]:
    print(row(T[c]))
best_v = max(V.values(), key=lambda r: (round(r["ndcg_k"], 6), round(r["psr"], 6),
                                        -abs(r["beta"] - 0.5) - abs(r["gamma"] - 0.5)))
best_t = max(T.values(), key=lambda r: r["ndcg_k"])
alpha1 = [r for r in T.values() if r["alpha"] == 1.0]
print("\n### Weights selected on validation (max val nDCG@k), evaluated on test\n\n" + hdr)
print(row(T[key(best_v)]) + f"  (val nDCG@k {best_v['ndcg_k']:.3f}, val PSR {best_v['psr']:.3f})")
print(f"\nDefault on test: nDCG@k {d['ndcg_k']:.3f}, PSR {d['psr']:.3f}.  Over the {len(alpha1)} alpha = 1 combinations on "
      f"test: nDCG@k {min(r['ndcg_k'] for r in alpha1):.3f}–{max(r['ndcg_k'] for r in alpha1):.3f}, "
      f"PSR {min(r['psr'] for r in alpha1):.3f}–{max(r['psr'] for r in alpha1):.3f}.  "
      f"Best test nDCG@k (oracle, not a valid selection): {best_t['alpha']:g}/{best_t['beta']:g}/{best_t['gamma']:g} "
      f"= {best_t['ndcg_k']:.3f}.")
