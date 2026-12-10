"""Shared harness for the additional baselines (reviewer request, 2026-12-09).

Every baseline is scored on EXACTLY the candidate sets of the paper's EEL row: ~/eel_rerun/evaluate.py --exp retrieval
--repo-pool on submit_1cdf6f2/instances_test_oldschema.jsonl + tier3_hunks.jsonl (Slurm job 17788615): retained T1/T2 hunks,
Tier-3 hunks, up to 50 same-repo T0 distractors drawn with random.Random(42), and the same random tiebreaks (the T0 draws and the
tiebreaks share that generator, exactly as in run_retrieval).  Metrics are computed with run_retrieval's definitions.

build_candidates() writes cands_<split>.jsonl once; every scorer reads it and writes scores_<name>.json = {iid: [score per candidate]};
metrics.py turns score files into the table.
"""
import json
import random
import re
import sys
from pathlib import Path

RERUN = Path("/home/x_yushe/eel_rerun")
if str(RERUN) not in sys.path:
    sys.path.insert(0, str(RERUN))

P = Path("/proj/test_extender/ICLR/EditBoundaryDetection")
G = P / "generalization_rebuild"
S = G / "strong_baselines"
O = G / "submit_1cdf6f2"
INST_TEST = O / "instances_test_oldschema.jsonl"
INST_ALL = G / "ft_noformat/instances_all_1cdf6f2_oldschema.jsonl"   # train/val instances (as train_m2_new / ce_trained_new)
TIER3 = O / "tier3_hunks.jsonl"
SPLITS = O / "splits.json"
EEL_CKPT = P / "checkpoints_submit/m2_new_1cdf6f2/best.pt"
CE_CKPT = P / "checkpoints_submit/ce_trained/new_with_cross"
PAPER_EEL = {"ndcg_k": 0.8066, "t1_recall": 0.7622, "t2_recall": 0.7962, "psr": 0.8780}
MAX_REQ = 2000   # cfg.data.max_req_chars


def read_jsonl(p):
    with open(p) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def build_candidates(out_path=S / "cands_test.jsonl"):
    """Replicates run_retrieval(repo_pool=True) on the test split."""
    from config import default_config as cfg
    from data.entailment_dataset import _render_hunk, _units_for_hunk
    from data.tier_labeler import label_instance_inplace
    from evaluate import load_tier3_lookup
    assert cfg.data.max_req_chars == MAX_REQ
    test_ids = set(json.load(open(SPLITS))["test_ids"])
    instances = [r for r in read_jsonl(INST_TEST) if r["instance_id"] in test_ids]
    tier3_lookup = load_tier3_lookup(str(TIER3))
    pool_by_repo = {}
    for inst in instances:
        iid = inst["instance_id"]
        label_instance_inplace(inst)
        for hunk in inst.get("gold_hunks", []):
            text = _render_hunk(hunk)
            if text.strip():
                pool_by_repo.setdefault(iid.split("__")[0], []).append((iid, text, hunk))
    rng = random.Random(42)
    n_written = 0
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
            if not any(t == 3 for t in tiers):   # no metric uses these issues; RNG already advanced as in evaluate.py
                continue
            rec = {
                "instance_id": iid, "repo": iid.split("__")[0],
                "req": inst.get("requirement", "")[:MAX_REQ],
                "test_texts": [tf["code"] for tf in inst.get("test_functions", []) if tf.get("code")],
                "test_names": [tf.get("name") or tf.get("test_id") or "" for tf in inst.get("test_functions", []) if tf.get("code")],
                "tiebreaks": tiebreaks,
                "cands": [{"text": t, "tier": tier, "from_issue": eid,
                           "hunk": {k: h.get(k) for k in ("filepath", "old_start_line", "hunk_diff", "context_before", "context_after")},
                           "orig_texts": [u["code"] for u in _units_for_hunk(h, source_units) if u.get("code")]}
                          for (t, tier, h, eid) in cands],
            }
            fh.write(json.dumps(rec) + "\n")
            n_written += 1
    print(f"wrote {n_written} issues to {out_path}", flush=True)
    return n_written


def load_candidates(path=S / "cands_test.jsonl", limit=None):
    rows = read_jsonl(path)
    return rows[:limit] if limit else rows


def metrics(issues, scores):
    """scores: {iid: [score per candidate]} -> run_retrieval metrics (means) and per-issue values.
    _dcg/_ndcg and the tier gains are copied from evaluate.py / config.py so this also runs in the vLLM env."""
    import math

    def _dcg(rels, k):
        return sum(r / math.log2(i + 2) for i, r in enumerate(rels[:k]))

    def _ndcg(rels, k):
        idcg = _dcg(sorted(rels, reverse=True), k)
        return _dcg(rels, k) / idcg if idcg > 0 else 0.0
    rel = {1: 3.0, 2: 2.0, 3: 0.0}
    nd, t1, t2, ps, per = [], [], [], [], []
    for r in issues:
        sc = scores[r["instance_id"]]
        tiers = [c["tier"] for c in r["cands"]]
        assert len(sc) == len(tiers), r["instance_id"]
        ranked = [t for _, t, _ in sorted(zip(sc, tiers, r["tiebreaks"]), key=lambda x: (x[0], x[2]), reverse=True)]
        k = sum(1 for t in tiers if t in (1, 2))
        n1 = sum(1 for t in tiers if t == 1)
        n2 = sum(1 for t in tiers if t == 2)
        nd.append(_ndcg([rel.get(t, 0.0) for t in ranked], k))
        v1 = sum(t == 1 for t in ranked[:k]) / n1 if n1 else None
        v2 = sum(t == 2 for t in ranked[:k]) / n2 if n2 else None
        if v1 is not None:
            t1.append(v1)
        if v2 is not None:
            t2.append(v2)
        g = [i for i, t in enumerate(ranked) if t in (1, 2)]
        t3 = [i for i, t in enumerate(ranked) if t == 3]
        ps.append(1.0 if min(t3) > max(g) else 0.0)
        per.append({"instance_id": r["instance_id"], "ndcg_k": nd[-1], "t1_recall": v1, "t2_recall": v2, "psr": ps[-1]})
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    return {"n": len(nd), "n_t1": len(t1), "n_t2": len(t2), "ndcg_k": mean(nd), "t1_recall": mean(t1),
            "t2_recall": mean(t2), "psr": mean(ps)}, per


def save_scores(name, scores, meta=None):
    json.dump({"name": name, "meta": meta or {}, "scores": scores}, open(S / f"scores_{name}.json", "w"))


def fmt(m):
    f = lambda v: "NA" if v is None else f"{v:.4f}"
    return f"n={m['n']} nDCG@k={f(m['ndcg_k'])} T1-Recall={f(m['t1_recall'])} T2-Recall={f(m['t2_recall'])} PSR={f(m['psr'])}"


# ---------- shared text helpers ----------

def truncate_chars(s, n):
    return s if len(s) <= n else s[:n] + "\n...[truncated]"


def tests_block(test_texts, max_chars=6000):
    out, used = [], 0
    for t in test_texts:
        if used + len(t) > max_chars:
            out.append(f"...[{len(test_texts) - len(out)} more test functions omitted]")
            break
        out.append(t)
        used += len(t)
    return "\n\n".join(out)


def orig_block(orig_texts, max_chars=4000):
    return truncate_chars("\n\n".join(orig_texts), max_chars) if orig_texts else "(no enclosing source unit found)"


def buggy_fixed(hunk_diff):
    """Old-side and new-side code of a hunk (context lines go to both), header line dropped."""
    old, new = [], []
    for line in (hunk_diff or "").splitlines():
        if line.startswith("@@"):
            continue
        if line.startswith("-"):
            old.append(line[1:])
        elif line.startswith("+"):
            new.append(line[1:])
        else:
            old.append(line[1:] if line.startswith(" ") else line)
            new.append(line[1:] if line.startswith(" ") else line)
    return "\n".join(old), "\n".join(new)


def word_tokens(text):
    """Tokenisation of DL4PatchCorrectness/Quatrain get_diff_files_frag: split on non-word characters."""
    return [t for t in re.split(r"\W+", text) if t]
