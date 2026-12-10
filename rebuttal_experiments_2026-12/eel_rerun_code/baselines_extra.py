"""Extra baselines for Exp 1: Cross-Encoder, CodeT5+, CodeRetriever.

Three additional zero-shot baselines for comparison with EEL:

1. cross_encoder  — Jointly encodes (REQ, HUNK) via cross-attention.
   Default model: cross-encoder/ms-marco-MiniLM-L-6-v2
   Uses AutoModelForSequenceClassification; no sentence-transformers needed.

2. codet5         — CodeT5+ 110M embedding bi-encoder.
   Default model: Salesforce/codet5p-110m-embedding  (trust_remote_code=True)
   cos-sim(encode(REQ), encode(HUNK))

3. coderetriever  — Code-search bi-encoder (Liu et al., EMNLP 2022).
   Default model: Lazyhope/unixcoder-nine-cpp
   Same bi-encoder pattern as baselines_pretrained.py; different code-search ckpt.

Usage:
    python baselines_extra.py --mode cross_encoder
    python baselines_extra.py --mode codet5
    python baselines_extra.py --mode coderetriever
    python baselines_extra.py --mode coderetriever \\
        --model Lazyhope/unixcoder-nine-cpp \\
        --output logs/baseline_coderetriever.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from config import default_config
from data.entailment_dataset import _render_hunk
from data.tier_labeler import label_instance_inplace
from evaluate import _dcg, _ndcg, load_test_instances, load_tier3_lookup

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)
_PER_ISSUE: list[dict] = []   # per-issue ranked [score, tier] lists (PER_ISSUE_OUT)

MAX_LENGTH = 512


# ---------------------------------------------------------------------------
# Encoder wrappers
# ---------------------------------------------------------------------------

class CrossEncoderScorer:
    """Joint (REQ, HUNK) encoder — no bi-encoder, full cross-attention."""

    def __init__(self, model_name: str, device: torch.device) -> None:
        log.info("Loading cross-encoder: %s", model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def score(self, req: str, hunk_texts: list[str], batch_size: int = 16) -> list[float]:
        """Score (req, hunk) pairs. Returns raw logit as relevance score."""
        all_scores: list[float] = []
        for i in range(0, len(hunk_texts), batch_size):
            batch = hunk_texts[i : i + batch_size]
            enc = self.tokenizer(
                [req] * len(batch),
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**enc).logits  # (B, num_labels)
            # num_labels=1 → relevance regression score
            scores = logits[:, 0].cpu().tolist()
            all_scores.extend(scores)
        return all_scores


class BiEncoder:
    """Mean-pool bi-encoder. Works for both CodeT5+ and CodeRetriever models."""

    def __init__(
        self,
        model_name: str,
        device: torch.device,
        trust_remote_code: bool = False,
    ) -> None:
        log.info("Loading bi-encoder: %s", model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=trust_remote_code
        )
        self.model = AutoModel.from_pretrained(
            model_name, trust_remote_code=trust_remote_code
        ).to(device)
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def encode(self, texts: list[str], batch_size: int = 32) -> torch.Tensor:
        """Return L2-normalised embeddings, shape (N, D)."""
        all_embs: list[torch.Tensor] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(self.device)
            out = self.model(**enc)

            # Handle both custom models (tensor output) and standard ModelOutput
            if isinstance(out, torch.Tensor):
                emb = out  # e.g. codet5p-110m-embedding returns embedding directly
            elif hasattr(out, "pooler_output") and out.pooler_output is not None:
                emb = out.pooler_output
            else:
                mask = enc["attention_mask"].unsqueeze(-1).float()
                emb = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

            emb = F.normalize(emb, dim=-1)
            all_embs.append(emb.cpu())
        return torch.cat(all_embs, dim=0)


# ---------------------------------------------------------------------------
# Shared evaluation loop
# ---------------------------------------------------------------------------

def _eval_loop(
    instances_path: str,
    tier3_path: str | None,
    score_fn,          # callable(inst, iid, req) -> list[float] over candidates
    model_label: str,
) -> dict[str, float]:
    cfg = default_config
    cfg.data.instances_lite_path = instances_path
    cfg.eval.tier3_path = tier3_path or ""

    instances = load_test_instances(cfg, all_instances=False)

    _T0 = __import__("t0_pool").T0Pool(instances) if __import__("os").environ.get("REPO_POOL") else None
    log.info("Test instances: %d", len(instances))

    tier3_lookup: dict[str, list[dict]] = {}
    if tier3_path:
        tier3_lookup = load_tier3_lookup(tier3_path)
        log.info("Tier-3 lookup: %d instances", len(tier3_lookup))

    tier_rel = cfg.eval.tier_relevance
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

        tiers      = [c[1] for c in candidates]
        has_tier3  = any(t == 3 for t in tiers)
        gold_total = sum(1 for t in tiers if t in (1, 2))
        tier2_total = sum(1 for t in tiers if t == 2)

        if gold_total == 0 or not has_tier3:
            continue

        hunk_texts = [c[0] for c in candidates]
        scores     = score_fn(req, hunk_texts)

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
        "model":       model_label,
        "n_instances": len(ndcg_vals),
        "ndcg_kgold":  float(np.mean(ndcg_vals))   if ndcg_vals   else 0.0,
        "t2_recall":   float(np.mean(t2_recall))    if t2_recall   else 0.0,
        "t1_recall":   float(np.mean(t1_recall))    if t1_recall   else 0.0,
        "n_t1": len(t1_recall), "n_t2": len(t2_recall),
        "perfect_sep": float(np.mean(perfect_sep))  if perfect_sep else 0.0,
    }

    log.info("=== %s ===", model_label)
    log.info("  nDCG@k_gold  mean=%.4f  n=%d", results["ndcg_kgold"],  results["n_instances"])
    log.info("  T2-Recall    mean=%.4f  n=%d", results["t2_recall"],   len(t2_recall))
    log.info("  Perfect-Sep  mean=%.4f  n=%d", results["perfect_sep"], len(perfect_sep))
    return results


# ---------------------------------------------------------------------------
# Per-mode runners
# ---------------------------------------------------------------------------

def run_cross_encoder(
    model_name: str,
    instances_path: str,
    tier3_path: str | None,
) -> dict[str, float]:
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scorer  = CrossEncoderScorer(model_name, device)

    def score_fn(req: str, hunk_texts: list[str]) -> list[float]:
        return scorer.score(req, hunk_texts)

    return _eval_loop(instances_path, tier3_path, score_fn, model_name)


def run_biencoder(
    model_name: str,
    instances_path: str,
    tier3_path: str | None,
    trust_remote_code: bool = False,
) -> dict[str, float]:
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = BiEncoder(model_name, device, trust_remote_code=trust_remote_code)

    def score_fn(req: str, hunk_texts: list[str]) -> list[float]:
        req_emb   = encoder.encode([req])          # (1, D)
        hunk_embs = encoder.encode(hunk_texts)     # (N, D)
        return (hunk_embs @ req_emb.T).squeeze(-1).tolist()

    return _eval_loop(instances_path, tier3_path, score_fn, model_name)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

_DEFAULTS = {
    "cross_encoder":  "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "codet5":         "Salesforce/codet5p-110m-embedding",
    "coderetriever":  "Lazyhope/unixcoder-nine-cpp",
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extra baselines for Exp 1")
    parser.add_argument(
        "--mode", choices=["cross_encoder", "codet5", "coderetriever"], required=True,
        help="Which baseline to run",
    )
    parser.add_argument(
        "--model", default=None,
        help="HuggingFace model name (overrides per-mode default)",
    )
    parser.add_argument(
        "--instances", default="data/processed/instances_full.jsonl",
    )
    parser.add_argument(
        "--tier3", default="data/cache/tier3_hunks.jsonl",
    )
    parser.add_argument(
        "--output", default=None,
        help="Optional path to save JSON results",
    )
    args = parser.parse_args()

    model_name = args.model or _DEFAULTS[args.mode]
    log.info("Mode: %s  Model: %s", args.mode, model_name)

    if args.mode == "cross_encoder":
        results = run_cross_encoder(model_name, args.instances, args.tier3)

    elif args.mode == "codet5":
        results = run_biencoder(
            model_name, args.instances, args.tier3,
            trust_remote_code=True,
        )

    elif args.mode == "coderetriever":
        results = run_biencoder(
            model_name, args.instances, args.tier3,
            trust_remote_code=False,
        )

    if __import__("os").environ.get("PER_ISSUE_OUT"):
        with open(__import__("os").environ["PER_ISSUE_OUT"], "w") as _fh:
            json.dump(_PER_ISSUE, _fh)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as fh:
            json.dump(results, fh, indent=2)
        log.info("Results saved → %s", args.output)
