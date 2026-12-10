"""Weight sensitivity of the EEL retention score  s(h) = a*sim(h,REQ) + b*max_t sim(h,TEST) + g*sim(h,ORIG).

Same checkpoint, data, candidate sets (T1/T2/T3 + up to 50 same-repo T0 distractors) and random tie-breaks as
`~/eel_rerun/evaluate.py --exp retrieval --repo-pool` (the command behind the EEL row).  The three similarities are
computed once per issue with the code of EntailmentEncoder.entailment_score (the TEST embeddings are encoded once
per issue instead of once per hunk, which gives the same values); every weight combination then re-ranks the same
candidates with the same tie-break draws.  Check: (1.0, 0.5, 0.5) on the test split must reproduce the EEL row.

Run from ~/eel_rerun (relative data/processed/splits.json, like evaluate.py):
    python weight_grid.py --checkpoint ... --instances ... --tier3 ... [--all-instances] --split-name test --out x.json
"""
import argparse
import json
import logging
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/x_yushe/eel_rerun")
from config import default_config  # noqa: E402
from data.entailment_dataset import _render_hunk, _units_for_hunk  # noqa: E402
from data.tier_labeler import label_instance_inplace  # noqa: E402
from evaluate import _ndcg, load_encoder, load_test_instances, load_tier3_lookup  # noqa: E402

G = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
COMBOS = [(1.0, b, g) for b in G for g in G] + [(0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 1.0)]


@torch.no_grad()
def components(encoder, hunk_texts, req, test_texts, orig_texts, dev):
    B = len(hunk_texts)
    h_emb = encoder.encode(hunk_texts, "HUNK", dev, True)
    r_emb = encoder.encode([req] * B, "REQ", dev, True)
    sim_test = torch.zeros(B, device=dev)
    if test_texts:
        t_embs = encoder.encode(test_texts, "TEST", dev, True)
        for i in range(B):
            sim_test[i] = (h_emb[i].unsqueeze(0) * t_embs).sum(-1).max()
    o_emb = torch.zeros(B, h_emb.size(-1), device=dev)
    for i, origs in enumerate(orig_texts):
        if origs:
            o_emb[i] = encoder.encode(origs, "ORIG", dev, True).mean(dim=0)
    sim_req = (h_emb * r_emb).sum(dim=-1)
    sim_orig = (h_emb * F.normalize(o_emb, dim=-1)).sum(dim=-1)
    return sim_req, sim_test, sim_orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--instances", required=True)
    ap.add_argument("--tier3", required=True)
    ap.add_argument("--all-instances", action="store_true")
    ap.add_argument("--split-name", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    cfg = default_config
    cfg.eval.checkpoint_path = args.checkpoint
    cfg.data.instances_lite_path = args.instances
    cfg.eval.tier3_path = args.tier3
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = load_encoder(cfg, dev)

    instances = load_test_instances(cfg, all_instances=args.all_instances)
    tier3_lookup = load_tier3_lookup(cfg.eval.tier3_path)
    pool_by_repo = {}
    for inst in instances:  # repo pool from the evaluated split only (as evaluate.py)
        iid = inst.get("instance_id", "")
        label_instance_inplace(inst)
        for hunk in inst.get("gold_hunks", []):
            text = _render_hunk(hunk)
            if text.strip():
                pool_by_repo.setdefault(iid.split("__")[0], []).append((iid, text, hunk))
    tier_rel = cfg.eval.tier_relevance
    rng = random.Random(42)
    acc = {c: {"ndcg": [], "t1": [], "t2": [], "psr": [], "ids": []} for c in COMBOS}

    for n_done, inst in enumerate(instances):
        label_instance_inplace(inst)
        iid = inst.get("instance_id", "")
        req = inst.get("requirement", "")[:cfg.data.max_req_chars]
        test_texts = [tf["code"] for tf in inst.get("test_functions", []) if tf.get("code")]
        source_units = inst.get("source_units", [])
        cands = []
        for hunk in inst.get("gold_hunks", []):
            text = _render_hunk(hunk)
            if text.strip():
                cands.append((text, hunk.get("tier_label") or 1, hunk))
        for hunk in tier3_lookup.get(iid, []):
            text = _render_hunk(hunk)
            if text.strip():
                cands.append((text, 3, hunk))
        pool = [(t, h) for (eid, t, h) in pool_by_repo.get(iid.split("__")[0], []) if eid != iid]
        if len(pool) > 50:
            pool = rng.sample(pool, 50)
        for text, hunk in pool:
            cands.append((text, 0, hunk))
        if len(cands) < 2:
            continue
        tiers = [c[1] for c in cands]
        has_t3 = any(t == 3 for t in tiers)
        k = sum(1 for t in tiers if t in (1, 2))
        n1 = sum(1 for t in tiers if t == 1)
        n2 = sum(1 for t in tiers if t == 2)
        if k == 0:
            continue
        tiebreaks = [rng.random() for _ in cands]  # drawn for every scored instance, as in evaluate.py
        if not has_t3:  # not part of any metric; skipping the encoding does not change the RNG sequence
            continue
        orig_texts = [[u["code"] for u in _units_for_hunk(c[2], source_units) if u.get("code")] for c in cands]
        sim_req, sim_test, sim_orig = components(encoder, [c[0] for c in cands], req, test_texts, orig_texts, dev)
        for (a, b, g) in COMBOS:
            scores = (a * sim_req + b * sim_test + g * sim_orig).tolist()
            ranked = [t for _, t, _ in sorted(zip(scores, tiers, tiebreaks), key=lambda x: (x[0], x[2]), reverse=True)]
            m = acc[(a, b, g)]
            m["ids"].append(iid)
            m["ndcg"].append(_ndcg([tier_rel.get(t, 0.0) for t in ranked], k))
            m["t1"].append(sum(t == 1 for t in ranked[:k]) / n1 if n1 else None)
            m["t2"].append(sum(t == 2 for t in ranked[:k]) / n2 if n2 else None)
            gold_r = [i for i, t in enumerate(ranked) if t in (1, 2)]
            t3_r = [i for i, t in enumerate(ranked) if t == 3]
            m["psr"].append(1.0 if min(t3_r) > max(gold_r) else 0.0)
        if n_done % 20 == 0:
            logging.info("%d / %d instances", n_done, len(instances))

    out = {"split": args.split_name, "checkpoint": args.checkpoint, "instances": args.instances, "results": []}
    for c, m in acc.items():
        mean = lambda xs: float(np.mean([x for x in xs if x is not None])) if any(x is not None for x in xs) else None
        out["results"].append({
            "alpha": c[0], "beta": c[1], "gamma": c[2], "n": len(m["ndcg"]),
            "n_t1": sum(x is not None for x in m["t1"]), "n_t2": sum(x is not None for x in m["t2"]),
            "ndcg_k": mean(m["ndcg"]), "t1_recall": mean(m["t1"]), "t2_recall": mean(m["t2"]), "psr": mean(m["psr"]),
            "per_issue": {"ids": m["ids"], "ndcg_k": m["ndcg"], "psr": m["psr"], "t1": m["t1"], "t2": m["t2"]},
        })
    json.dump(out, open(args.out, "w"))
    d = next(r for r in out["results"] if (r["alpha"], r["beta"], r["gamma"]) == (1.0, 0.5, 0.5))
    print(f"[{args.split_name}] default (1.0,0.5,0.5): n={d['n']} nDCG@k={d['ndcg_k']:.4f} T1-Recall={d['t1_recall']:.4f} "
          f"T2-Recall={d['t2_recall']:.4f} PSR={d['psr']:.4f}", flush=True)


if __name__ == "__main__":
    main()
