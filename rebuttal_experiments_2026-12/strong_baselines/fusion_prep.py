"""EEL + Cross-Encoder combination (reviewer: "combining EEL with complementary approaches such as the Cross-Encoder
baseline may yield better results"), step 1 (GPU): per-candidate scores on the VALIDATION split, used to choose the
fusion weight (fusion.py), so the test split is never used for any choice.
  - validation candidate sets built exactly like common.build_candidates (= run_retrieval, repo pool, same RNG use),
    from ft_noformat/instances_val_1cdf6f2_oldschema.jsonl (the validation instances of the weight grid)
  - EEL (paper checkpoint, 1/0.5/0.5): self-check against the weight grid's validation numbers (nDCG@k .871, PSR .838)
  - Cross-Encoder of Table V (checkpoints_submit/ce_trained/new_with_cross, requirement + hunk)
  - full-input Cross-Encoder ce_full (checkpoints_submit/strong_baselines/ce_full, same text as train_baselines.py);
    the test split is rescored from the saved checkpoint and compared with scores_ce_full.json
usage (cwd ~/eel_rerun, gpu_env312): fusion_prep.py
"""
import json
import random
import sys
from pathlib import Path

import torch

S = Path(__file__).resolve().parent
sys.path.insert(0, str(S))
import common as C  # noqa: E402
from prep_eval import per_issue, score_eel_like  # noqa: E402

INST_VAL = C.G / "ft_noformat/instances_val_1cdf6f2_oldschema.jsonl"
CE_FULL = C.P / "checkpoints_submit/strong_baselines/ce_full"
VAL_CHECK = {"ndcg_k": 0.871, "psr": 0.838}   # weight_grid/grid_summary.md, validation, default weights


def build_val(out_path):
    """common.build_candidates with the validation instances (no split filter, as weight_grid.py --all-instances)."""
    from config import default_config as cfg  # noqa: F401
    from data.entailment_dataset import _render_hunk, _units_for_hunk
    from data.tier_labeler import label_instance_inplace
    from evaluate import load_tier3_lookup
    instances = list(C.read_jsonl(INST_VAL))
    tier3_lookup = load_tier3_lookup(str(C.TIER3))
    pool_by_repo = {}
    for inst in instances:
        iid = inst["instance_id"]
        label_instance_inplace(inst)
        for hunk in inst.get("gold_hunks", []):
            text = _render_hunk(hunk)
            if text.strip():
                pool_by_repo.setdefault(iid.split("__")[0], []).append((iid, text, hunk))
    rng = random.Random(42)
    n = 0
    with open(out_path, "w") as fh:
        for inst in instances:
            label_instance_inplace(inst)
            iid = inst["instance_id"]
            source_units = inst.get("source_units", [])
            cands = []
            for hunk in inst.get("gold_hunks", []):
                text = _render_hunk(hunk)
                if text.strip():
                    cands.append((text, hunk.get("tier_label") or 1, hunk, iid))
            for hunk in tier3_lookup.get(iid, []):
                text = _render_hunk(hunk)
                if text.strip():
                    cands.append((text, 3, hunk, iid))
            pool = [(t, h, eid) for (eid, t, h) in pool_by_repo.get(iid.split("__")[0], []) if eid != iid]
            if len(pool) > 50:
                pool = rng.sample(pool, 50)
            for text, hunk, eid in pool:
                cands.append((text, 0, hunk, eid))
            if len(cands) < 2:
                continue
            tiers = [c[1] for c in cands]
            if sum(1 for t in tiers if t in (1, 2)) == 0:
                continue
            tiebreaks = [rng.random() for _ in cands]
            if not any(t == 3 for t in tiers):
                continue
            rec = {"instance_id": iid, "repo": iid.split("__")[0], "req": inst.get("requirement", "")[:C.MAX_REQ],
                   "test_texts": [tf["code"] for tf in inst.get("test_functions", []) if tf.get("code")],
                   "test_names": [tf.get("name") or tf.get("test_id") or "" for tf in inst.get("test_functions", []) if tf.get("code")],
                   "tiebreaks": tiebreaks,
                   "cands": [{"text": t, "tier": tier, "from_issue": eid,
                              "hunk": {k: h.get(k) for k in ("filepath", "old_start_line", "hunk_diff", "context_before", "context_after")},
                              "orig_texts": [u["code"] for u in _units_for_hunk(h, source_units) if u.get("code")]}
                             for (t, tier, h, eid) in cands]}
            fh.write(json.dumps(rec) + "\n")
            n += 1
    print(f"wrote {n} validation issues to {out_path}", flush=True)


def full_text_a(req, tests, orig):  # = train_baselines.full_text_a
    return ("Requirement: " + req[:1200] + "\nTests: " + "\n".join(tests)[:1200]
            + "\nOriginal code: " + ("\n".join(orig) if orig else "(none)")[:1000])


def score_ce_full(issues, dev):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(CE_FULL))
    model = AutoModelForSequenceClassification.from_pretrained(str(CE_FULL)).to(dev).eval()
    out = {}
    with torch.no_grad():
        for r in issues:
            vals = []
            for i in range(0, len(r["cands"]), 32):
                cs = r["cands"][i:i + 32]
                enc = tok([full_text_a(r["req"], r["test_texts"], c["orig_texts"]) for c in cs], [c["text"][:1500] for c in cs],
                          padding=True, truncation="longest_first", max_length=1024, return_tensors="pt").to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vals += model(**enc).logits[:, 0].float().tolist()
            out[r["instance_id"]] = vals
    del model
    torch.cuda.empty_cache()
    return out


def save(name, scores, meta):
    json.dump({"name": name, "meta": meta, "scores": scores}, open(S / f"scores_val_{name}.json", "w"))


def main():
    dev = torch.device("cuda")
    vpath = S / "cands_val.jsonl"
    if not vpath.exists():
        build_val(vpath)
    val = C.load_candidates(vpath)
    test = C.load_candidates()
    print("validation issues", len(val), "candidates", sum(len(r["cands"]) for r in val), flush=True)

    eel = score_eel_like(C.EEL_CKPT, 1.0, 0.5, 0.5, val, dev)
    m, _ = C.metrics(val, eel)
    bad = {k: (round(m[k], 3), v) for k, v in VAL_CHECK.items() if abs(round(m[k], 3) - v) > 0.0005}
    print("EEL val", C.fmt(m), "| CHECK vs weight grid validation:", "PASSED" if not bad else f"FAILED {bad}", flush=True)
    save("eel", eel, {"checkpoint": str(C.EEL_CKPT), "weights": [1.0, 0.5, 0.5]})

    from baselines_extra import CrossEncoderScorer
    ce = CrossEncoderScorer(str(C.CE_CKPT), dev)
    s = per_issue(val, lambda r: ce.score(r["req"], [c["text"] for c in r["cands"]]))
    save("cross_encoder", s, {"checkpoint": str(C.CE_CKPT)})
    print("Cross-Encoder (Table V) val", C.fmt(C.metrics(val, s)[0]), flush=True)
    del ce
    torch.cuda.empty_cache()

    t = score_ce_full(test, dev)
    old = json.load(open(S / "scores_ce_full.json"))["scores"]
    diff = max(abs(a - b) for i in t for a, b in zip(t[i], old[i]))
    print("ce_full test rescored from checkpoint:", C.fmt(C.metrics(test, t)[0]), "| stored:", C.fmt(C.metrics(test, old)[0]),
          f"| max |score diff| {diff:.4f}", flush=True)
    s = score_ce_full(val, dev)
    save("ce_full", s, {"checkpoint": str(CE_FULL)})
    print("ce_full val", C.fmt(C.metrics(val, s)[0]), flush=True)


if __name__ == "__main__":
    main()
