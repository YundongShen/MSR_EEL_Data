"""BM25 lexical baseline for Exp 1.

Scores each candidate hunk as BM25(tokenize(REQ), tokenize(HUNK)).
Candidate set includes both gold hunks (T1/T2) and Tier-3 scope-creep
hunks, matching the evaluation setup used by evaluate.py.

No GPU needed — runs on login node or CPU-only allocation.

Usage:
    python baselines_bm25.py
    python baselines_bm25.py --instances data/processed/instances_full.jsonl \\
                              --tier3     data/cache/tier3_hunks.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from config import default_config
from data.entailment_dataset import _render_hunk
from data.tier_labeler import label_instance_inplace
from evaluate import _ndcg, load_test_instances, load_tier3_lookup

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)
_PER_ISSUE: list[dict] = []   # per-issue ranked [score, tier] lists (PER_ISSUE_OUT)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z_]\w*", text.lower())


def run_bm25_baseline(
    instances_path: str,
    tier3_path: str | None,
    all_instances: bool = False,
) -> dict[str, float]:
    cfg = default_config
    cfg.data.instances_lite_path = instances_path
    cfg.eval.tier3_path = tier3_path or ""

    instances = load_test_instances(cfg, all_instances=all_instances)

    _T0 = __import__("t0_pool").T0Pool(instances) if __import__("os").environ.get("REPO_POOL") else None
    log.info("Test instances: %d", len(instances))

    tier3_lookup: dict[str, list[dict]] = {}
    if tier3_path:
        tier3_lookup = load_tier3_lookup(tier3_path)
        log.info("Tier-3 lookup: %d instances", len(tier3_lookup))

    tier_rel    = cfg.eval.tier_relevance
    ndcg_vals:   list[float] = []
    t2_recall:   list[float] = []
    t1_recall: list[float] = []
    perfect_sep: list[float] = []

    for idx, inst in enumerate(instances):
        label_instance_inplace(inst)
        iid = inst.get("instance_id", "")
        req = inst.get("requirement", "")[:cfg.data.max_req_chars]

        candidates: list[tuple[str, int]] = []
        for hunk in inst.get("gold_hunks", []):
            text = _render_hunk(hunk)
            if text.strip():
                candidates.append((text, hunk.get("tier_label") or 1))
        for hunk in tier3_lookup.get(iid, []):
            text = _render_hunk(hunk)
            if text.strip():
                candidates.append((text, 3))

        if _T0 is not None:
            candidates += [(t, 0) for t in _T0.draw(iid)]
        if len(candidates) < 2:
            continue

        tiers       = [c[1] for c in candidates]
        has_tier3   = any(t == 3 for t in tiers)
        gold_total  = sum(1 for t in tiers if t in (1, 2))
        tier2_total = sum(1 for t in tiers if t == 2)

        if gold_total == 0 or not has_tier3:
            continue

        hunk_texts = [c[0] for c in candidates]
        corpus     = [_tokenize(h) for h in hunk_texts]
        bm25       = BM25Okapi(corpus)
        scores     = bm25.get_scores(_tokenize(req)).tolist()

        ranked     = sorted(zip(scores, tiers), key=lambda x: x[0], reverse=True)
        _PER_ISSUE.append({"instance_id": iid, "ranked": [[float(sc), int(t)] for sc, t in ranked]})
        ranked_rel = [tier_rel.get(t, 0.0) for _, t in ranked]

        ndcg_vals.append(_ndcg(ranked_rel, gold_total))

        if tier2_total > 0:
            tier2_in_top = sum(1 for _, t in ranked[:gold_total] if t == 2)
            t2_recall.append(tier2_in_top / tier2_total)
        tier1_total = sum(1 for t in tiers if t == 1)
        if tier1_total > 0:
            t1_recall.append(sum(1 for _, t in ranked[:gold_total] if t == 1) / tier1_total)

        gold_positions = [i for i, (_, t) in enumerate(ranked) if t in (1, 2)]
        t3_positions   = [i for i, (_, t) in enumerate(ranked) if t == 3]
        if gold_positions and t3_positions:
            perfect_sep.append(float(max(gold_positions) < min(t3_positions)))

        if (idx + 1) % 50 == 0:
            log.info("  processed %d / %d instances", idx + 1, len(instances))

    results = {
        "model":       "BM25",
        "n_instances": len(ndcg_vals),
        "ndcg_kgold":  float(np.mean(ndcg_vals))   if ndcg_vals   else 0.0,
        "t2_recall":   float(np.mean(t2_recall))    if t2_recall   else 0.0,
        "t1_recall":   float(np.mean(t1_recall))    if t1_recall   else 0.0,
        "n_t1": len(t1_recall), "n_t2": len(t2_recall),
        "perfect_sep": float(np.mean(perfect_sep))  if perfect_sep else 0.0,
    }

    log.info("=== BM25 ===")
    log.info("  nDCG@k_gold  mean=%.4f  n=%d", results["ndcg_kgold"],  results["n_instances"])
    log.info("  T2-Recall    mean=%.4f  n=%d", results["t2_recall"],   len(t2_recall))
    log.info("  Perfect-Sep  mean=%.4f  n=%d", results["perfect_sep"], len(perfect_sep))

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BM25 lexical baseline")
    parser.add_argument(
        "--instances", default="data/processed/instances_full.jsonl",
    )
    parser.add_argument(
        "--tier3", default="data/cache/tier3_hunks.jsonl",
    )
    parser.add_argument("--all-instances", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    results = run_bm25_baseline(
        instances_path=args.instances,
        tier3_path=args.tier3,
        all_instances=args.all_instances,
    )

    if __import__("os").environ.get("PER_ISSUE_OUT"):
        with open(__import__("os").environ["PER_ISSUE_OUT"], "w") as _fh:
            json.dump(_PER_ISSUE, _fh)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as fh:
            json.dump(results, fh, indent=2)
        log.info("Results saved → %s", args.output)
