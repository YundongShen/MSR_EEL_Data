"""Supervised baselines trained on the SAME hunk-retention data as the paper's Cross-Encoder baseline
(ce_trained_new.slurm: train split of ft_noformat/instances_all_1cdf6f2_oldschema.jsonl, retained = gold_hunks, non-retained =
submit_1cdf6f2/tier3_hunks.jsonl, checkpoint/epoch chosen on the validation split), then scored on the paper's test candidate sets.

modes
  ce_full     Cross-Encoder (UniXCoder) that reads the SAME evidence as EEL: text_a = requirement + fail-to-pass tests + original code,
              text_b = hunk; 1024 tokens; otherwise the paper Cross-Encoder recipe (train_ce.py: per retained hunk, softmax over
              [retained, <=4 Tier-3 of the issue, 3 retained hunks of other same-repo issues], lr 2e-5, 3 epochs, best val loss)
  coderanker  CodeRanker (Inala et al., NeurIPS 2022): CodeBERT sequence classifier on (requirement, hunk) with fault-aware classes
              {retained, Tier-3 of this issue, hunk of another issue}, class-weighted CE, lr 1e-4, wd 0.01, batch 16 x 32;
              score = P(retained)
  appt        APPT (Zhang et al., TSE 2024): bert-base-uncased applied to the old-side and new-side code of the hunk (lower-cased,
              head+tail truncation to 512), token states concatenated, 2-layer BiLSTM(256), linear head, BCE, AdamW 5e-5, batch 16;
              score = P(retained)   (no requirement input, as in APPT)
  tian20      Tian et al. (ASE 2020): BERT-large (cased, whole-word masking) embeddings (mean of the second-to-last layer, 360 tokens)
              of old-side and new-side code; features [old - new, old * new, cosine, euclidean]; logistic regression (L2, C = 1);
              score = P(retained)   (no requirement input, as in the original)
  quatrain    Quatrain (Tian et al., ASE 2022): CodeTrans T5-large commit-message generation describes each hunk; BERT-large embeddings
              of the requirement (bug report) and the description; Quatrain's QA-attention BiLSTM network; BCE, Adam, batch 128,
              <= 10 epochs, early stop on validation AUC (patience 1); score = P(answers the issue)
Deviations from the originals (hunk-level task, our splits) are listed in README_deviations in the summary.
usage (cwd ~/eel_rerun, gpu_env312): train_baselines.py --mode M [--pilot]
"""
import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "/proj/test_extender/ICLR/EditBoundaryDetection/generalization_rebuild/strong_baselines")
import common as C  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

DEV = torch.device("cuda")
CKPT_DIR = C.P / "checkpoints_submit/strong_baselines"
N_CROSS = 3
MAX_T3 = 4


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- data
def load_split(name, limit=None):
    from data.entailment_dataset import _render_hunk
    ids = set(json.load(open(C.SPLITS))[name + "_ids"])
    insts = {}
    for r in C.read_jsonl(C.INST_ALL):
        if r["instance_id"] in ids and r.get("gold_hunks"):
            pos = [{"text": _render_hunk(h), "hunk": h} for h in r["gold_hunks"]]
            pos = [p for p in pos if p["text"].strip()]
            if pos:
                insts[r["instance_id"]] = {"req": r.get("requirement", "")[:C.MAX_REQ], "units": r.get("source_units", []),
                                           "tests": [t["code"] for t in r.get("test_functions", []) if t.get("code")],
                                           "pos": pos, "t3": []}
    for r in C.read_jsonl(C.TIER3):
        if r["instance_id"] in insts:
            t3 = [{"text": _render_hunk(h), "hunk": h} for h in r.get("tier3_hunks", [])]
            insts[r["instance_id"]]["t3"] = [t for t in t3 if t["text"].strip()]
    if limit:
        keep = sorted(insts)[:limit]
        insts = {k: insts[k] for k in keep}
    log(f"{name}: {len(insts)} issues, retained {sum(len(v['pos']) for v in insts.values())}, "
        f"Tier-3 {sum(len(v['t3']) for v in insts.values())}, issues with Tier-3 {sum(bool(v['t3']) for v in insts.values())}")
    return insts


def orig_of(hunk, units):
    from data.entailment_dataset import _units_for_hunk
    return [u["code"] for u in _units_for_hunk(hunk, units) if u.get("code")]


def same_repo_pool(insts):
    pool = {}
    for iid, v in insts.items():
        pool.setdefault(iid.split("__")[0], []).extend((iid, p) for p in v["pos"])
    return pool


def cross_negs(iid, pool, rng, n=N_CROSS):
    cand = [p for (eid, p) in pool.get(iid.split("__")[0], []) if eid != iid]
    return rng.sample(cand, min(n, len(cand)))


def pointwise(insts, rng, cross=True):
    """(iid, item, label) with label 0 = retained, 1 = Tier-3 of this issue, 2 = retained hunk of another same-repo issue."""
    pool = same_repo_pool(insts)
    out = []
    for iid, v in insts.items():
        for p in v["pos"]:
            out.append((iid, p, 0))
            if cross:
                out += [(iid, q, 2) for q in cross_negs(iid, pool, rng)]
        out += [(iid, t, 1) for t in v["t3"]]
    return out


def test_items(issues):
    return [(r, c) for r in issues for c in r["cands"]]


def unflatten(issues, vals):
    out, i = {}, 0
    for r in issues:
        out[r["instance_id"]] = [float(x) for x in vals[i:i + len(r["cands"])]]
        i += len(r["cands"])
    return out


def finish(mode, issues, vals, meta, tag):
    scores = unflatten(issues, vals)
    name = mode + (("_" + tag) if tag else "")
    C.save_scores(name, scores, meta)
    m, _ = C.metrics(issues, scores)
    log(f"[{name}] TEST {C.fmt(m)}")


def auc(scores, labels):
    s = np.asarray(scores); y = np.asarray(labels)
    order = s.argsort(); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    npos = y.sum(); nneg = len(y) - npos
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)) if npos and nneg else float("nan")


# ---------------------------------------------------------------- ce_full
def full_text_a(req, tests, orig):
    return ("Requirement: " + req[:1200] + "\nTests: " + "\n".join(tests)[:1200]
            + "\nOriginal code: " + ("\n".join(orig) if orig else "(none)")[:1000])


def run_ce_full(tr, va, issues, args):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    tok = AutoTokenizer.from_pretrained("microsoft/unixcoder-base")
    model = AutoModelForSequenceClassification.from_pretrained("microsoft/unixcoder-base", num_labels=1).to(DEV)
    ML = 1024

    def groups(insts, rng):
        pool = same_repo_pool(insts)
        out = []
        for iid, v in insts.items():
            for p in v["pos"]:
                negs = rng.sample(v["t3"], min(MAX_T3, len(v["t3"]))) + cross_negs(iid, pool, rng)
                if negs:
                    out.append((iid, [p] + negs))
        return out

    def group_logits(insts, iid, items):
        v = insts[iid]
        a = [full_text_a(v["req"], v["tests"], orig_of(it["hunk"], v["units"])) for it in items]
        enc = tok(a, [it["text"][:1500] for it in items], padding=True, truncation="longest_first", max_length=ML,
                  return_tensors="pt").to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(**enc).logits[:, 0].float()

    rng = random.Random(42)
    val = groups(va, random.Random(7))
    n_groups = len(groups(tr, random.Random(0)))
    epochs, accum = (1 if args.pilot else 3), 8
    steps = math.ceil(n_groups / accum) * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-4)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    log(f"ce_full: train groups/epoch {n_groups}, val groups {len(val)}, steps {steps}")
    best, best_state, best_ep = float("inf"), None, None
    for ep in range(1, epochs + 1):
        model.train()
        train = groups(tr, rng); rng.shuffle(train)
        tot = 0.0; opt.zero_grad()
        for k, (iid, items) in enumerate(train, 1):
            loss = F.cross_entropy(group_logits(tr, iid, items).unsqueeze(0), torch.zeros(1, dtype=torch.long, device=DEV)) / accum
            loss.backward(); tot += loss.item() * accum
            if k % accum == 0 or k == len(train):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad()
            if k % 2000 == 0:
                log(f"  epoch {ep} group {k}/{len(train)} loss {tot / k:.4f}")
        model.eval()
        with torch.no_grad():
            vl = sum(F.cross_entropy(group_logits(va, iid, it).unsqueeze(0), torch.zeros(1, dtype=torch.long, device=DEV)).item()
                     for iid, it in val) / max(1, len(val))
        log(f"ce_full epoch {ep} train_loss {tot / len(train):.4f} val_loss {vl:.4f}")
        if vl < best:
            best, best_ep, best_state = vl, ep, {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    vals = []
    with torch.no_grad():
        for r in issues:
            for i in range(0, len(r["cands"]), 32):
                cs = r["cands"][i:i + 32]
                enc = tok([full_text_a(r["req"], r["test_texts"], c["orig_texts"]) for c in cs], [c["text"][:1500] for c in cs],
                          padding=True, truncation="longest_first", max_length=ML, return_tensors="pt").to(DEV)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vals += model(**enc).logits[:, 0].float().tolist()
    if not args.pilot:
        out = CKPT_DIR / "ce_full"; out.mkdir(parents=True, exist_ok=True); model.save_pretrained(out); tok.save_pretrained(out)
    return vals, {"best_epoch": best_ep, "best_val_loss": best, "max_length": ML}


# ---------------------------------------------------------------- coderanker
def run_coderanker(tr, va, issues, args):
    from transformers import AutoTokenizer, RobertaForSequenceClassification, get_linear_schedule_with_warmup
    tok = AutoTokenizer.from_pretrained("microsoft/codebert-base")
    model = RobertaForSequenceClassification.from_pretrained("microsoft/codebert-base", num_labels=3).to(DEV)
    rng = random.Random(42)
    train = pointwise(tr, rng); val = pointwise(va, random.Random(7))
    cnt = np.bincount([l for *_, l in train], minlength=3)
    w = torch.tensor(cnt.sum() / (3 * np.maximum(cnt, 1)), dtype=torch.float, device=DEV)
    log(f"coderanker: train examples {len(train)} per class {cnt.tolist()}, class weights {[round(x, 3) for x in w.tolist()]}")
    bs, accum = 16, 32
    max_epochs = 1 if args.pilot else 30
    steps = math.ceil(len(train) / (bs * accum)) * max_epochs
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    def batch_logits(insts, batch):
        enc = tok([insts[iid]["req"] for iid, _, _ in batch], [it["text"] for _, it, _ in batch], padding=True, truncation=True,
                  max_length=512, return_tensors="pt").to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(**enc).logits.float()

    best, best_state, best_ep, bad = float("inf"), None, None, 0
    for ep in range(1, max_epochs + 1):
        model.train(); rng.shuffle(train); opt.zero_grad(); tot = 0.0; nb = 0
        for b, i in enumerate(range(0, len(train), bs), 1):
            batch = train[i:i + bs]
            y = torch.tensor([l for *_, l in batch], device=DEV)
            loss = F.cross_entropy(batch_logits(tr, batch), y, weight=w) / accum
            loss.backward(); tot += loss.item() * accum; nb += 1
            if b % accum == 0 or i + bs >= len(train):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad()
        model.eval(); vl = 0.0
        with torch.no_grad():
            for i in range(0, len(val), 64):
                batch = val[i:i + 64]
                vl += F.cross_entropy(batch_logits(va, batch), torch.tensor([l for *_, l in batch], device=DEV), weight=w,
                                      reduction="sum").item()
        vl /= len(val)
        log(f"coderanker epoch {ep} train_loss {tot / nb:.4f} val_loss {vl:.4f}")
        if vl < best:
            best, best_ep, bad = vl, ep, 0
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 3:
                break
    model.load_state_dict(best_state); model.eval(); vals = []
    with torch.no_grad():
        for r in issues:
            for i in range(0, len(r["cands"]), 64):
                cs = r["cands"][i:i + 64]
                enc = tok([r["req"]] * len(cs), [c["text"] for c in cs], padding=True, truncation=True, max_length=512,
                          return_tensors="pt").to(DEV)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vals += model(**enc).logits.float().softmax(-1)[:, 0].tolist()
    return vals, {"best_epoch": best_ep, "best_val_loss": best, "class_counts": cnt.tolist()}


# ---------------------------------------------------------------- APPT
class APPT(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import AutoModel
        self.bert = AutoModel.from_pretrained("google-bert/bert-base-uncased")
        self.lstm = nn.LSTM(768 * 2, 256, num_layers=2, batch_first=True, dropout=0.5, bidirectional=True)
        self.head = nn.Linear(512, 1)

    def forward(self, ib, mb, i_f, mf):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hb = self.bert(input_ids=ib, attention_mask=mb).last_hidden_state
            hf = self.bert(input_ids=i_f, attention_mask=mf).last_hidden_state
        x = torch.cat([hb, hf], dim=-1).float()
        lengths = torch.maximum(mb.sum(1), mf.sum(1)).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.head(torch.cat([h[-2], h[-1]], dim=-1)).squeeze(-1)


def appt_encode(tok, texts):
    ids, masks = [], []
    for t in texts:
        x = tok(t.lower(), add_special_tokens=True)["input_ids"]
        if len(x) > 512:
            x = x[:256] + x[-256:]
        ids.append(x + [0] * (512 - len(x))); masks.append([1] * len(x) + [0] * (512 - len(x)))
    return torch.tensor(ids, device=DEV), torch.tensor(masks, device=DEV)


def side_texts(hunk):
    old, new = C.buggy_fixed(hunk.get("hunk_diff"))
    before = "\n".join(hunk.get("context_before") or []); after = "\n".join(hunk.get("context_after") or [])
    join = lambda s: "\n".join(p for p in (before, s, after) if p.strip())
    return join(old), join(new)


def run_appt(tr, va, issues, args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    model = APPT().to(DEV)
    rng = random.Random(42)
    mk = lambda insts: [(side_texts(it["hunk"]), 1.0 if l == 0 else 0.0) for _, it, l in pointwise(insts, rng, cross=False)]
    train, val = mk(tr), mk(va)
    log(f"appt: train {len(train)} (retained {sum(y for _, y in train):.0f}), val {len(val)}")
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
    bs, max_epochs = 16, (1 if args.pilot else 10)

    def logits(batch):
        ib, mb = appt_encode(tok, [b for (b, _), _ in batch]); i_f, mf = appt_encode(tok, [f for (_, f), _ in batch])
        return model(ib, mb, i_f, mf)

    best, best_state, best_ep, bad = float("inf"), None, None, 0
    for ep in range(1, max_epochs + 1):
        model.train(); rng.shuffle(train); tot = 0.0; nb = 0
        for i in range(0, len(train), bs):
            batch = train[i:i + bs]
            loss = F.binary_cross_entropy_with_logits(logits(batch), torch.tensor([y for _, y in batch], device=DEV))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
        model.eval(); vl = 0.0
        with torch.no_grad():
            for i in range(0, len(val), 32):
                batch = val[i:i + 32]
                vl += F.binary_cross_entropy_with_logits(logits(batch), torch.tensor([y for _, y in batch], device=DEV),
                                                         reduction="sum").item()
        vl /= len(val)
        log(f"appt epoch {ep} train_loss {tot / nb:.4f} val_loss {vl:.4f}")
        if vl < best:
            best, best_ep, bad = vl, ep, 0
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 2:
                break
    model.load_state_dict(best_state); model.eval(); vals = []
    items = [side_texts(c["hunk"]) for _, c in test_items(issues)]
    with torch.no_grad():
        for i in range(0, len(items), 32):
            ib, mb = appt_encode(tok, [b for b, _ in items[i:i + 32]]); i_f, mf = appt_encode(tok, [f for _, f in items[i:i + 32]])
            vals += torch.sigmoid(model(ib, mb, i_f, mf)).tolist()
    return vals, {"best_epoch": best_ep, "best_val_loss": best}


# ---------------------------------------------------------------- BERT-large embeddings (Tian 2020, Quatrain)
class BertLarge:
    """bert-as-service style sentence vector: mean over tokens of the second-to-last layer, max_seq_len 360."""

    def __init__(self):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained("bert-large-cased-whole-word-masking")
        self.model = AutoModel.from_pretrained("bert-large-cased-whole-word-masking", torch_dtype=torch.bfloat16).to(DEV).eval()
        self.cache = {}

    @torch.no_grad()
    def encode(self, texts, bs=64):
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        for i in range(0, len(todo), bs):
            chunk = todo[i:i + bs]
            e = self.tok(chunk, padding=True, truncation=True, max_length=360, return_tensors="pt").to(DEV)
            h = self.model(**e, output_hidden_states=True).hidden_states[-2].float()
            m = e["attention_mask"].unsqueeze(-1).float()
            for t, v in zip(chunk, ((h * m).sum(1) / m.sum(1)).cpu()):
                self.cache[t] = v
        return torch.stack([self.cache[t] for t in texts])


def tian_features(E, hunks):
    olds, news = zip(*[side_texts(h) for h in hunks])
    b = E.encode([" ".join(C.word_tokens(t)) for t in olds]); p = E.encode([" ".join(C.word_tokens(t)) for t in news])
    cos = F.cosine_similarity(b, p, dim=-1).unsqueeze(-1); euc = (b - p).norm(dim=-1, keepdim=True)
    return torch.cat([b - p, b * p, cos, euc], dim=-1)


def fit_logreg(X, y, C_reg=1.0, iters=500):
    """sklearn LogisticRegression(lbfgs, L2, C) objective: C * sum(logloss) + 0.5 * ||w||^2 (intercept unpenalised)."""
    X = X.to(DEV); y = y.to(DEV)
    w = torch.zeros(X.shape[1], device=DEV, requires_grad=True); b = torch.zeros(1, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=iters, tolerance_grad=1e-7, tolerance_change=1e-10, history_size=50,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = C_reg * F.binary_cross_entropy_with_logits(X @ w + b, y, reduction="sum") + 0.5 * (w * w).sum()
        loss.backward()
        return loss
    for _ in range(20):
        opt.step(closure)
    return w.detach(), b.detach()


def run_tian20(tr, va, issues, args):
    E = BertLarge()
    rng = random.Random(42)
    data = pointwise(tr, rng, cross=False)   # same training split as the other baselines (LR has nothing to select on val)
    X = tian_features(E, [it["hunk"] for _, it, _ in data])
    y = torch.tensor([1.0 if l == 0 else 0.0 for *_, l in data])
    log(f"tian20: {len(data)} training hunks, feature dim {X.shape[1]}")
    w, b = fit_logreg(X, y)
    tr_acc = ((X.to(DEV) @ w + b > 0).float().cpu() == y).float().mean().item()
    Xt = tian_features(E, [c["hunk"] for _, c in test_items(issues)]).to(DEV)
    vals = torch.sigmoid(Xt @ w + b).tolist()
    return vals, {"train_accuracy": tr_acc, "n_train": len(data)}


# ---------------------------------------------------------------- Quatrain
class QuatrainNet(nn.Module):
    """Port of Quatrain experiment/deep_learning.py get_qa_attention (Keras) to PyTorch."""

    def __init__(self):
        super().__init__()
        self.qenc = nn.LSTM(16, 16, batch_first=True, bidirectional=True)
        self.aenc = nn.LSTM(16, 16, batch_first=True, bidirectional=True)
        self.dense = nn.Linear(64 * 64, 1024)
        self.out = nn.Linear(1, 1)

    def forward(self, x):
        q = x[:, :1024].reshape(-1, 64, 16); a = x[:, 1024:].reshape(-1, 64, 16)
        q, _ = self.qenc(q); a, _ = self.aenc(a)
        q = q[..., :16] + q[..., 16:]; a = a[..., :16] + a[..., 16:]           # merge_mode="sum"
        att = F.normalize(q, dim=-1) @ F.normalize(a, dim=-1).transpose(1, 2)   # Dot(axes=2, normalize=True)
        att = self.dense(att.flatten(1))                                        # Dense(1024), reshape/flatten are identity
        sim = F.cosine_similarity(q.flatten(1), att, dim=-1).unsqueeze(-1)      # Dot(axes=1, normalize=True)
        return self.out(sim).squeeze(-1)                                        # Dense(1, sigmoid) -> logit


def codetrans_input(hunk):
    fp = hunk.get("filepath") or ""
    import re
    text = f"--- a/{fp}\n+++ b/{fp}\n" + (hunk.get("hunk_diff") or "")
    return " ".join(re.findall(r"\w+|[^\w\s]+", text))   # nltk WordPunctTokenizer pattern


def describe(hunks, bs=48):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    name = "SEBIS/code_trans_t5_large_commit_generation_transfer_learning_finetune"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name, torch_dtype=torch.bfloat16).to(DEV).eval()
    texts = list(dict.fromkeys(codetrans_input(h) for h in hunks))
    out = {}
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            chunk = texts[i:i + bs]
            e = tok(chunk, padding=True, truncation=True, max_length=512, return_tensors="pt").to(DEV)
            g = model.generate(**e, max_new_tokens=64)
            for t, d in zip(chunk, tok.batch_decode(g, skip_special_tokens=True)):
                out[t] = d.strip()
            if i % (bs * 40) == 0:
                log(f"  described {i + len(chunk)}/{len(texts)}: {out[chunk[0]][:100]!r}")
    del model
    torch.cuda.empty_cache()
    return out


def run_quatrain(tr, va, issues, args):
    rng = random.Random(42)
    train, val = pointwise(tr, rng), pointwise(va, random.Random(7))
    tests = test_items(issues)
    desc = describe([it["hunk"] for _, it, _ in train + val] + [c["hunk"] for _, c in tests])
    E = BertLarge()

    def feats(reqs, hunks):
        return torch.cat([E.encode(reqs), E.encode([desc[codetrans_input(h)] for h in hunks])], dim=-1)
    Xtr = feats([tr[i]["req"] for i, _, _ in train], [it["hunk"] for _, it, _ in train])
    Xva = feats([va[i]["req"] for i, _, _ in val], [it["hunk"] for _, it, _ in val])
    Xte = feats([r["req"] for r, _ in tests], [c["hunk"] for _, c in tests])
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp(min=1e-6)                           # StandardScaler fit on training features
    Xtr, Xva, Xte = [((X - mu) / sd).to(DEV) for X in (Xtr, Xva, Xte)]
    ytr = torch.tensor([1.0 if l == 0 else 0.0 for *_, l in train], device=DEV)
    yva = [1 if l == 0 else 0 for *_, l in val]
    log(f"quatrain: train {len(train)} (positives {int(ytr.sum())}), val {len(val)}")
    torch.manual_seed(42)
    net = QuatrainNet().to(DEV); opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    best, best_state, best_ep = -1.0, None, None
    for ep in range(1, (2 if args.pilot else 10) + 1):
        net.train(); perm = torch.randperm(len(Xtr), device=DEV)
        for i in range(0, len(perm), 128):
            idx = perm[i:i + 128]
            loss = F.binary_cross_entropy_with_logits(net(Xtr[idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            va_auc = auc(net(Xva).cpu().numpy(), yva)
        log(f"quatrain epoch {ep} val_auc {va_auc:.4f}")
        if va_auc > best:
            best, best_ep = va_auc, ep
            best_state = copy.deepcopy(net.state_dict())
        elif ep - best_ep >= 1:     # EarlyStopping(monitor="val_auc", patience=1); keep the best weights
            break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad():
        vals = torch.sigmoid(net(Xte)).tolist()
    json.dump({k: v for k, v in list(desc.items())[:200]}, open(C.S / "logs/quatrain_description_examples.json", "w"), indent=1)
    return vals, {"best_epoch": best_ep, "best_val_auc": best}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["ce_full", "coderanker", "appt", "tian20", "quatrain"])
    ap.add_argument("--pilot", action="store_true", help="60 train / 30 val issues, 1-2 epochs, 3 test issues")
    args = ap.parse_args()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    tr = load_split("train", 60 if args.pilot else None)
    va = load_split("val", 30 if args.pilot else None)
    issues = C.load_candidates(limit=3 if args.pilot else None)
    t0 = time.time()
    vals, meta = {"ce_full": run_ce_full, "coderanker": run_coderanker, "appt": run_appt, "tian20": run_tian20,
                  "quatrain": run_quatrain}[args.mode](tr, va, issues, args)
    meta["seconds"] = round(time.time() - t0)
    finish(args.mode, issues, vals, meta, "pilot" if args.pilot else "")
    log("meta", json.dumps(meta))


if __name__ == "__main__":
    main()
