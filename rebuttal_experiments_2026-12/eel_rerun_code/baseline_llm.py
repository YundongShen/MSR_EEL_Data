"""LLM-judge baseline: Qwen2.5-Coder-32B-Instruct scores each candidate hunk for an issue.

Same protocol as baselines_pretrained.py / baselines_bm25.py: test split, candidates = gold hunks (T1/T2)
+ Tier-3 hunks, issues with at least one gold and one Tier-3 hunk, same metrics.
The model sees the requirement (first max_req_chars characters) and the rendered hunk, and answers
A = must retain, B = optional, C = remove.  Score = 2*P(A) + P(B) from the next-token probabilities.
"""
from __future__ import annotations

import argparse, json, logging
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import default_config
from data.entailment_dataset import _render_hunk
from data.tier_labeler import label_instance_inplace
from evaluate import _ndcg, load_test_instances, load_tier3_lookup

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

INSTR = """You are reviewing one code change (a "hunk") that was proposed to fix a GitHub issue. Decide how necessary this hunk is for a correct fix of the issue.

Categories:
A = Must Retain: if this hunk were deleted, the issue would still be broken, or the fix would be incomplete or incorrect.
B = Optional: reasonable and plausibly helpful, but the issue is still correctly resolved without it (for example a nearby cleanup, a docstring update, or a defensive check that is not strictly required).
C = Remove: unrelated to the issue, duplicates a change made by another hunk, or looks actively wrong or inconsistent with the surrounding code.
"""
MAX_HUNK_CHARS = 8000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--instances", required=True)
    ap.add_argument("--tier3", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--scores-out", default=None)
    args = ap.parse_args()

    cfg = default_config
    cfg.data.instances_lite_path = args.instances
    cfg.eval.tier3_path = args.tier3
    instances = load_test_instances(cfg)
    tier3_lookup = load_tier3_lookup(args.tier3)
    log.info("Test instances: %d", len(instances))
    log.info("Tier-3 lookup: %d instances", len(tier3_lookup))

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    ids = [tok.encode(x, add_special_tokens=False) for x in ("A", "B", "C")]
    assert all(len(i) == 1 for i in ids), ids
    ids = [i[0] for i in ids]

    def score(req: str, hunk_text: str) -> tuple[float, list[float]]:
        user = (INSTR + "\nIssue:\n%s\n\nHunk (context and diff):\n%s\n\nAnswer with a single letter: A, B or C."
                % (req, hunk_text[:MAX_HUNK_CHARS]))
        msgs = [{"role": "system", "content": "You are a careful code reviewer."}, {"role": "user", "content": user}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=12000).to("cuda")
        with torch.no_grad():
            logits = model(**enc).logits[0, -1].float()
        p = torch.softmax(logits[ids], dim=0).tolist()
        return 2 * p[0] + p[1], p

    tier_rel = cfg.eval.tier_relevance
    ndcg_vals, t1_recall, t2_recall, perfect_sep, dump = [], [], [], [], []
    for inst in instances:
        label_instance_inplace(inst)
        iid = inst.get("instance_id", "")
        req = inst.get("requirement", "")[:cfg.data.max_req_chars]
        candidates = []
        for hunk in inst.get("gold_hunks", []):
            text = _render_hunk(hunk)
            if text.strip():
                candidates.append((text, hunk.get("tier_label") or 1))
        for hunk in tier3_lookup.get(iid, []):
            text = _render_hunk(hunk)
            if text.strip():
                candidates.append((text, 3))
        if len(candidates) < 2:
            continue
        tiers = [c[1] for c in candidates]
        gold_total = sum(1 for t in tiers if t in (1, 2))
        tier1_total = sum(1 for t in tiers if t == 1)
        tier2_total = sum(1 for t in tiers if t == 2)
        if gold_total == 0 or 3 not in tiers:
            continue

        scored = [score(req, c[0]) for c in candidates]
        scores = [s for s, _ in scored]
        ranked = sorted(zip(scores, tiers), key=lambda x: x[0], reverse=True)
        ndcg_vals.append(_ndcg([tier_rel.get(t, 0.0) for _, t in ranked], gold_total))
        if tier2_total > 0:
            t2_recall.append(sum(1 for _, t in ranked[:gold_total] if t == 2) / tier2_total)
        if tier1_total > 0:
            t1_recall.append(sum(1 for _, t in ranked[:gold_total] if t == 1) / tier1_total)
        gold_pos = [i for i, (_, t) in enumerate(ranked) if t in (1, 2)]
        t3_pos = [i for i, (_, t) in enumerate(ranked) if t == 3]
        perfect_sep.append(float(max(gold_pos) < min(t3_pos)))
        dump.append({"instance_id": iid, "tiers": tiers, "scores": scores, "probs_ABC": [p for _, p in scored]})
        log.info("  %d issues scored (%s: %d candidates)", len(ndcg_vals), iid, len(candidates))

    results = {
        "model": args.model, "score": "2*P(A)+P(B)", "n_instances": len(ndcg_vals),
        "ndcg_kgold": float(np.mean(ndcg_vals)), "t2_recall": float(np.mean(t2_recall)),
        "t1_recall": float(np.mean(t1_recall)), "n_t1": len(t1_recall), "n_t2": len(t2_recall),
        "perfect_sep": float(np.mean(perfect_sep)),
    }
    log.info("=== %s ===", args.model)
    log.info("  nDCG@k_gold  mean=%.4f  n=%d", results["ndcg_kgold"], results["n_instances"])
    log.info("  T1-Recall    mean=%.4f  n=%d", results["t1_recall"], len(t1_recall))
    log.info("  T2-Recall    mean=%.4f  n=%d", results["t2_recall"], len(t2_recall))
    log.info("  Perfect-Sep  mean=%.4f  n=%d", results["perfect_sep"], len(perfect_sep))
    Path(args.output).write_text(json.dumps(results, indent=2))
    if args.scores_out:
        Path(args.scores_out).write_text(json.dumps(dump))


if __name__ == "__main__":
    main()
