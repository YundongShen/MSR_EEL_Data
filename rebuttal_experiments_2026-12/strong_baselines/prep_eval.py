"""Step 1: candidate sets + EEL self-check + cheap baselines on the SAME candidate sets.

  - writes cands_test.jsonl (common.build_candidates)
  - EEL (checkpoint of the paper's EEL row) scored exactly like run_retrieval; stops unless it reproduces .8066/.7622/.7962/.8780
  - REQ-only (Table V row: ~/eel_rerun/checkpoints/exp2_req_only, weights 1/0/0, as tables_1cdf6f2.slurm), Cross-Encoder (trained,
    new_with_cross), BM25 / CodeBERT / GraphCodeBERT / UniXCoder / CodeT5+ with the Table V scorers
  - CodeSage-large-v2 (Zhang et al., ICLR 2024): zero-shot REQ-HUNK cosine, and the same untrained encoder given EEL's inputs
    (cos(REQ,H) + 0.5 max_t cos(TEST_t,H) + 0.5 cos(mean ORIG,H))
usage (cwd ~/eel_rerun): prep_eval.py [--only name,...]
"""
import argparse
import sys

sys.path.insert(0, "/proj/test_extender/ICLR/EditBoundaryDetection/generalization_rebuild/strong_baselines")
import common as C  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def score_eel_like(ckpt, a, b, g, issues, dev):
    from config import default_config as cfg
    from evaluate import load_encoder
    cfg.eval.checkpoint_path = str(ckpt)
    enc = load_encoder(cfg, dev)
    out = {}
    with torch.no_grad():
        for r in issues:
            n = len(r["cands"])
            out[r["instance_id"]] = enc.entailment_score(
                hunk_texts=[c["text"] for c in r["cands"]], req_texts=[r["req"]] * n, test_texts=[r["test_texts"]] * n,
                orig_texts=[c["orig_texts"] for c in r["cands"]], device=dev, alpha=a, beta=b, gamma=g,
                use_projection=True).tolist()
    del enc
    torch.cuda.empty_cache()
    return out


def per_issue(issues, fn):
    return {r["instance_id"]: [float(x) for x in fn(r)] for r in issues}


class CodeSage:
    def __init__(self, dev, name="codesage/codesage-large-v2"):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True, add_eos_token=True)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModel.from_pretrained(name, trust_remote_code=True, torch_dtype=torch.bfloat16).to(dev).eval()
        self.dev = dev

    @torch.no_grad()
    def encode(self, texts, bs=16):
        outs = []
        for i in range(0, len(texts), bs):
            enc = self.tok(texts[i:i + bs], padding=True, truncation=True, max_length=1024, return_tensors="pt").to(self.dev)
            o = self.model(**enc)
            outs.append(F.normalize(o.pooler_output.float(), dim=-1).cpu())
        return torch.cat(outs) if outs else torch.zeros(0, 2048)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    only = set(filter(None, args.only.split(",")))
    want = lambda n: not only or n in only
    dev = torch.device("cuda")

    if not (C.S / "cands_test.jsonl").exists():
        C.build_candidates()
    issues = C.load_candidates()
    print("issues", len(issues), "candidates", sum(len(r["cands"]) for r in issues), flush=True)

    # ---- EEL self-check (always) ----
    eel = score_eel_like(C.EEL_CKPT, 1.0, 0.5, 0.5, issues, dev)
    m, _ = C.metrics(issues, eel)
    bad = {k: (round(m[k], 4), v) for k, v in C.PAPER_EEL.items() if abs(m[k] - v) > 0.00005}
    print("EEL", C.fmt(m), "| CHECK vs paper EEL row:", "PASSED" if not bad else f"FAILED {bad}", flush=True)
    if bad:
        raise SystemExit("candidate sets differ from the paper's EEL evaluation; stopping")
    C.save_scores("eel", eel, {"checkpoint": str(C.EEL_CKPT), "weights": [1.0, 0.5, 0.5]})

    if want("req_only"):
        s = score_eel_like(C.RERUN / "checkpoints/exp2_req_only/best.pt", 1.0, 0.0, 0.0, issues, dev)
        C.save_scores("req_only", s, {"checkpoint": "~/eel_rerun/checkpoints/exp2_req_only/best.pt (old_v1)", "weights": [1, 0, 0]})
        print("REQ-only", C.fmt(C.metrics(issues, s)[0]), flush=True)

    if want("cross_encoder"):
        from baselines_extra import CrossEncoderScorer
        ce = CrossEncoderScorer(str(C.CE_CKPT), dev)
        s = per_issue(issues, lambda r: ce.score(r["req"], [c["text"] for c in r["cands"]]))
        C.save_scores("cross_encoder", s, {"checkpoint": str(C.CE_CKPT)})
        print("Cross-Encoder", C.fmt(C.metrics(issues, s)[0]), flush=True)
        del ce

    if want("bm25"):
        from baselines_bm25 import _tokenize
        from rank_bm25 import BM25Okapi
        s = per_issue(issues, lambda r: BM25Okapi([_tokenize(c["text"]) for c in r["cands"]]).get_scores(_tokenize(r["req"])).tolist())
        C.save_scores("bm25", s)
        print("BM25", C.fmt(C.metrics(issues, s)[0]), flush=True)

    from baselines_pretrained import PretrainedEncoder
    for name in ("codebert-base", "graphcodebert-base", "unixcoder-base"):
        if not want(name):
            continue
        e = PretrainedEncoder("microsoft/" + name, dev)
        s = per_issue(issues, lambda r: (e.encode([c["text"] for c in r["cands"]]) @ e.encode([r["req"]]).T).squeeze(-1).tolist())
        C.save_scores(name, s)
        print(name, C.fmt(C.metrics(issues, s)[0]), flush=True)
        del e
    if want("codet5"):
        from baselines_extra import BiEncoder
        e = BiEncoder("Salesforce/codet5p-110m-embedding", dev, trust_remote_code=True)
        s = per_issue(issues, lambda r: (e.encode([c["text"] for c in r["cands"]]) @ e.encode([r["req"]]).T).squeeze(-1).tolist())
        C.save_scores("codet5", s)
        print("CodeT5+", C.fmt(C.metrics(issues, s)[0]), flush=True)
        del e

    if want("codesage"):
        cs = CodeSage(dev)
        s_req, s_multi = {}, {}
        for r in issues:
            H = cs.encode([c["text"] for c in r["cands"]])
            q = cs.encode([r["req"]])
            sim_req = (H @ q.T).squeeze(-1)
            T = cs.encode(r["test_texts"]) if r["test_texts"] else None
            sim_test = (H @ T.T).max(dim=1).values if T is not None else torch.zeros(len(H))
            sim_orig = torch.zeros(len(H))
            for i, c in enumerate(r["cands"]):
                if c["orig_texts"]:
                    o = F.normalize(cs.encode(c["orig_texts"]).mean(0), dim=-1)
                    sim_orig[i] = H[i] @ o
            s_req[r["instance_id"]] = sim_req.tolist()
            s_multi[r["instance_id"]] = (sim_req + 0.5 * sim_test + 0.5 * sim_orig).tolist()
        C.save_scores("codesage_req", s_req, {"model": "codesage/codesage-large-v2"})
        C.save_scores("codesage_multiview", s_multi, {"model": "codesage/codesage-large-v2", "weights": [1, 0.5, 0.5]})
        print("CodeSage REQ-HUNK", C.fmt(C.metrics(issues, s_req)[0]), flush=True)
        print("CodeSage multi-view (untrained)", C.fmt(C.metrics(issues, s_multi)[0]), flush=True)


if __name__ == "__main__":
    main()
