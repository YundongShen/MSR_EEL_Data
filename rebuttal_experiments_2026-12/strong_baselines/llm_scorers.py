"""LLM-based baselines on the paper's test candidate sets (common.py), run with vLLM (/proj/test_extender/ICLR/vllm_env).

modes (several modes of one model can share one load: --modes judge_req,judge_full,sc_full)
  judge_req   LLM judge given the requirement + hunk (prompt of ~/eel_rerun/baseline_llm.py); score = 2 P(A) + P(B)
  judge_full  LLM judge given the SAME evidence as EEL: requirement + fail-to-pass tests + original code + hunk; score = 2 P(A) + P(B)
  sc_full     self-consistency (Wang et al., ICLR 2023) on judge_full: N sampled chains of thought, score = mean vote (A=2, B=1, C=0)
  verifier    SWE-Gym verifier (Pan et al., ICML 2025; SWE-Gym/OpenHands-32B-Verifier) in its training prompt format
              (verifier_template.json, copied verbatim from SWE-Gym/OpenHands-Verifier-Trajectories); the hunk is shown as the
              agent's change after it viewed the original code and the tests; score = P(YES) at "<judgement>"
  llm4pc      LLM4PatchCorrect (Zhou et al., TSE 2024) adapted to hunks: base code LM, guidance "bug-trace-testcase-similar"
              (no traces exist -> skipped), the 10 most similar labelled training-split hunks (UniXCoder cosine) as demonstrations,
              label words correct / wrong; score = log P(" correct") - log P(" wrong") of the label continuation
usage: llm_scorers.py --model PATH --modes m1,m2 [--tp 2] [--limit N] [--tag pilot]
"""
import argparse
import json
import math
import re
import sys
import time

sys.path.insert(0, "/proj/test_extender/ICLR/EditBoundaryDetection/generalization_rebuild/strong_baselines")
import common as C  # noqa: E402

INSTR = """You are reviewing one code change (a "hunk") that was proposed to fix a GitHub issue. Decide how necessary this hunk is for a correct fix of the issue.

Categories:
A = Must Retain: if this hunk were deleted, the issue would still be broken, or the fix would be incomplete or incorrect.
B = Optional: reasonable and plausibly helpful, but the issue is still correctly resolved without it (for example a nearby cleanup, a docstring update, or a defensive check that is not strictly required).
C = Remove: unrelated to the issue, duplicates a change made by another hunk, or looks actively wrong or inconsistent with the surrounding code.
"""
MAX_HUNK_CHARS = 8000
SYS = "You are a careful code reviewer."


def chat(tok, user, system=SYS):
    return tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True)


def user_req(r, c):
    return (INSTR + "\nIssue:\n%s\n\nHunk (context and diff):\n%s\n\nAnswer with a single letter: A, B or C."
            % (r["req"], c["text"][:MAX_HUNK_CHARS]))


def user_full(r, c, final):
    # issue-level evidence first (shared prefix across the issue's candidates), candidate-level evidence last
    return (INSTR + "\nIssue:\n" + r["req"]
            + "\n\nFail-to-pass tests (tests that the complete fix must make pass):\n" + C.tests_block(r["test_texts"])
            + "\n\nOriginal code that the hunk modifies (before the change):\n" + C.orig_block(c["orig_texts"])
            + "\n\nHunk in file %s (context and diff):\n%s\n\n" % (c["hunk"].get("filepath") or "?", c["text"][:MAX_HUNK_CHARS])
            + final)


FINAL_LETTER = "Answer with a single letter: A, B or C."
FINAL_COT = ("Think step by step: explain briefly (at most 120 words) whether the issue needs this hunk, "
             "then finish with a last line of the form 'Answer: X' where X is A, B or C.")


def letter_scores(llm, tok, prompts):
    from vllm import SamplingParams
    ids = [tok.encode(x, add_special_tokens=False) for x in ("A", "B", "C")]
    assert all(len(i) == 1 for i in ids), ids
    ids = [i[0] for i in ids]
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20, allowed_token_ids=ids)
    outs = llm.generate(prompts, sp)
    res, missing = [], 0
    for o in outs:
        lp = o.outputs[0].logprobs[0]
        p = [math.exp(lp[i].logprob) if i in lp else 0.0 for i in ids]
        missing += sum(i not in lp for i in ids)
        z = sum(p) or 1.0
        p = [x / z for x in p]
        res.append(2 * p[0] + p[1])
    return res, missing


def sc_scores(llm, prompts, n, seed):
    from vllm import SamplingParams
    sp = SamplingParams(n=n, temperature=0.7, top_p=0.95, max_tokens=384, seed=seed)
    outs = llm.generate(prompts, sp)
    val = {"A": 2.0, "B": 1.0, "C": 0.0}
    res, unparsed, votes_all = [], 0, []
    for o in outs:
        votes = []
        for s in o.outputs:
            m = re.findall(r"Answer:\s*\**\s*\(?([ABC])\b", s.text)
            if m:
                votes.append(m[-1])
            else:
                unparsed += 1
        votes_all.append("".join(votes))
        res.append(sum(val[v] for v in votes) / len(votes) if votes else 1.0)
    return res, unparsed, votes_all


# ---------------- SWE-Gym verifier ----------------
def verifier_prompts(tok, issues):
    T = json.load(open(C.S / "verifier_template.json"))
    sep = T["sep"]

    def turn(n, role, content):
        return f"*** Turn {n} - {role} ***\n{content.rstrip()}\n" + sep

    prompts = []
    for r in issues:
        d = r["instance_id"].rsplit("-", 1)[0]
        ws = f"/workspace/{d}"
        t1 = (T["turn1_user_prefix"].replace("getmoto__moto__4.1", d) + "<pr_description>\n" + r["req"] + "\n</pr_description>"
              + T["turn1_user_suffix"])
        tests = C.tests_block(r["test_texts"])
        for c in r["cands"]:
            fp = c["hunk"].get("filepath") or "unknown.py"
            diff = f"diff --git a/{fp} b/{fp}\n--- a/{fp}\n+++ b/{fp}\n" + (c["hunk"].get("hunk_diff") or c["text"])[:MAX_HUNK_CHARS]
            log = (T["header"] + turn(1, "USER", t1)
                   + turn(1, "ASSISTANT", f"Let me look at the code that is relevant to the PR description.\n\n<function=str_replace_editor>\n"
                          f"<parameter=command>view</parameter>\n<parameter=path>{ws}/{fp}</parameter>\n</function>")
                   + turn(2, "USER", f"EXECUTION RESULT of [str_replace_editor]:\nHere's the result of running `cat -n` on {ws}/{fp}:\n"
                          + C.orig_block(c["orig_texts"]))
                   + turn(2, "ASSISTANT", "Let me also look at the tests that should pass once the issue is fixed.\n\n<function=execute_bash>\n"
                          "<parameter=command>cat failing_tests.py</parameter>\n</function>")
                   + turn(3, "USER", "EXECUTION RESULT of [execute_bash]:\ncat failing_tests.py\n" + tests)
                   + turn(3, "ASSISTANT", "I have edited the source code to resolve the issue. Let me show the change.\n\n<function=execute_bash>\n"
                          f"<parameter=command>cd {ws} && git diff</parameter>\n</function>")
                   + turn(4, "USER", f"EXECUTION RESULT of [execute_bash]:\ncd {ws} && git diff\n" + diff)
                   + f"*** Turn 4 - ASSISTANT ***\nThe change above resolves the issue described in the PR description.\n\n<function=finish>\n\n"
                   + T["pre_end"] + T["footer"])
            prompts.append(tok.apply_chat_template([{"role": "system", "content": T["system"]}, {"role": "user", "content": log}],
                                                   tokenize=False, add_generation_prompt=True) + "<judgement>")
    return prompts


def verifier_scores(llm, tok, prompts):
    from vllm import SamplingParams
    pre = tok.encode("<judgement>", add_special_tokens=False)
    ids = []
    for w in ("YES", "NO"):
        full = tok.encode("<judgement>" + w + "</judgement>", add_special_tokens=False)
        assert full[:len(pre)] == pre, (w, full, pre)
        ids.append(full[len(pre)])
    print("verifier answer token ids YES/NO:", ids, [tok.decode([i]) for i in ids], flush=True)
    outs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20, allowed_token_ids=ids))
    res = []
    for o in outs:
        lp = o.outputs[0].logprobs[0]
        p = [math.exp(lp[i].logprob) if i in lp else 0.0 for i in ids]
        res.append(p[0] / (sum(p) or 1.0))
    return res


# ---------------- LLM4PatchCorrect ----------------
def patch_text(h):
    fp = h.get("filepath") or ""
    return f"--- a/{fp}\n+++ b/{fp}\n" + (h.get("hunk_diff") or "")


def llm4pc_prompts(tok, issues, k=10, thr=None, max_tokens=4000):
    # thr: the original keeps demos with similarity > 0.9 under its own fine-tuned (unreleased) sentence encoder; with UniXCoder
    # no train hunk reaches 0.9 (pilot 18661466: 0 demos for 74 of 74), so the top-k demos are used without a threshold.
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    split = json.load(open(C.SPLITS))
    train_ids = set(split["train_ids"])
    corpus = []   # (text, label word)
    for r in C.read_jsonl(C.INST_ALL):
        if r["instance_id"] in train_ids:
            corpus += [(patch_text(h), "correct") for h in r.get("gold_hunks", []) if h.get("hunk_diff")]
    for r in C.read_jsonl(C.TIER3):
        if r["instance_id"] in train_ids:
            corpus += [(patch_text(h), "wrong") for h in r.get("tier3_hunks", []) if h.get("hunk_diff")]
    print("LLM4PatchCorrect demonstration corpus (train split):", len(corpus),
          "correct", sum(l == "correct" for _, l in corpus), flush=True)
    etok = AutoTokenizer.from_pretrained("microsoft/unixcoder-base")
    emod = AutoModel.from_pretrained("microsoft/unixcoder-base").cuda().eval()

    @torch.no_grad()
    def emb(texts, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            e = etok(texts[i:i + bs], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            h = emod(**e).last_hidden_state
            m = e["attention_mask"].unsqueeze(-1).float()
            out.append(F.normalize((h * m).sum(1) / m.sum(1), dim=-1))
        return torch.cat(out)
    E = emb([t for t, _ in corpus])
    label_tpl = " Q: It was wrong or correct? A: It was"
    prompts, n_demos, top1 = [], [], 0.0
    for r in issues:
        Q = emb([patch_text(c["hunk"]) for c in r["cands"]])
        sims, idx = (Q @ E.T).topk(k, dim=1)
        top1 += sims[:, 0].sum().item()
        bug = "\nThe bug refers to " + r["req"] + " \n"
        tests = "\nOriginally the buggy code cannot pass some failing test cases and now the patched code can pass them." \
                + C.tests_block(r["test_texts"], 3000) + "\n"
        for ci, c in enumerate(r["cands"]):
            demos = []
            for s, j in zip(sims[ci].tolist(), idx[ci].tolist()):   # most similar first
                if thr is None or s > thr:
                    words = corpus[j][0].split()
                    demos.append(" ".join(words[:int(s * len(words))]) + label_tpl + " " + corpus[j][1] + " ")
            body = patch_text(c["hunk"])[:4000] + label_tpl
            head = bug + tests
            while True:   # keep the input patch whole: drop the least similar demonstrations until the prompt fits
                sim_seg = ("\nFor your reference, there are labeled examples similar to the input patch: " + "".join(demos)) if demos else ""
                p = head + sim_seg + "\n" + body
                if len(tok.encode(p)) <= max_tokens - 16 or not demos:
                    break
                demos = demos[:-1]
            n_demos.append(len(demos))
            prompts.append(p)
    del emod
    torch.cuda.empty_cache()
    print("demonstrations per candidate: mean %.2f, zero for %d of %d, top-1 similarity mean %.3f" % (sum(n_demos) / len(n_demos), n_demos.count(0), len(n_demos), top1 / max(1, len(n_demos))),
          flush=True)
    return prompts


def continuation_scores(llm, tok, prompts, words=(" correct", " wrong")):
    """log P(" correct" | prompt) - log P(" wrong" | prompt), the summed label-continuation NLL of LLM4PatchCorrect."""
    from vllm import SamplingParams
    ids = [tok.encode(w, add_special_tokens=False) for w in words]
    if all(len(i) == 1 for i in ids):   # single-token labels: the next-token log-probabilities are exactly the continuation NLLs
        ids = [i[0] for i in ids]
        print("label tokens are single tokens:", ids, flush=True)
        outs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20, allowed_token_ids=ids))
        res = []
        for o in outs:
            lp = o.outputs[0].logprobs[0]
            v = [lp[i].logprob if i in lp else -1e9 for i in ids]
            res.append(v[0] - v[1])
        return res
    print("label words span several tokens:", ids, "-> prompt_logprobs in chunks of 4 prompts", flush=True)
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0)
    full = [p + w for p in prompts for w in words]
    outs = []
    for i in range(0, len(full), 4 * len(words)):   # prompt_logprobs materialise full-vocabulary rows: keep batches small
        outs += llm.generate(full[i:i + 4 * len(words)], sp, use_tqdm=False)
    res = []
    for i in range(0, len(outs), len(words)):
        lls = []
        for j, w in enumerate(words):
            o = outs[i + j]
            n_w = len(tok.encode(prompts[i // len(words)] + w)) - len(tok.encode(prompts[i // len(words)]))
            toks, plp = o.prompt_token_ids, o.prompt_logprobs
            lls.append(sum(plp[t][toks[t]].logprob for t in range(len(toks) - n_w, len(toks))))
        res.append(lls[0] - lls[1])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--modes", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--n-samples", type=int, default=5)
    ap.add_argument("--max-model-len", type=int, default=16384)
    args = ap.parse_args()
    from vllm import LLM
    issues = C.load_candidates(limit=args.limit)
    print("issues", len(issues), "candidates", sum(len(r["cands"]) for r in issues), flush=True)
    modes = args.modes.split(",")
    llm4pc_p = None
    if "llm4pc" in modes:   # demonstration retrieval needs the GPU before vLLM takes it
        from transformers import AutoTokenizer
        llm4pc_p = llm4pc_prompts(AutoTokenizer.from_pretrained(args.model), issues)
    llm = LLM(model=args.model, tensor_parallel_size=args.tp, dtype="bfloat16", max_model_len=args.max_model_len,
              enable_prefix_caching=True, gpu_memory_utilization=0.90, seed=0)
    tok = llm.get_tokenizer()
    flat = [(r, c) for r in issues for c in r["cands"]]

    def unflatten(vals):
        out, i = {}, 0
        for r in issues:
            out[r["instance_id"]] = vals[i:i + len(r["cands"])]
            i += len(r["cands"])
        return out

    for mode in modes:
        t0 = time.time()
        meta = {"model": args.model, "mode": mode}
        if mode == "judge_req":
            prompts = [chat(tok, user_req(r, c)) for r, c in flat]
            vals, miss = letter_scores(llm, tok, prompts)
            meta["missing_letter_logprobs"] = miss
        elif mode == "judge_full":
            prompts = [chat(tok, user_full(r, c, FINAL_LETTER)) for r, c in flat]
            vals, miss = letter_scores(llm, tok, prompts)
            meta["missing_letter_logprobs"] = miss
        elif mode == "sc_full":
            prompts = [chat(tok, user_full(r, c, FINAL_COT)) for r, c in flat]
            vals, unparsed, votes = sc_scores(llm, prompts, args.n_samples, seed=0)
            meta.update({"n_samples": args.n_samples, "unparsed_samples": unparsed, "votes": votes})
        elif mode == "verifier":
            prompts = verifier_prompts(tok, issues)
            vals = verifier_scores(llm, tok, prompts)
        elif mode == "llm4pc":
            prompts = llm4pc_p
            vals = continuation_scores(llm, tok, prompts)
        else:
            raise SystemExit("unknown mode " + mode)
        lens = sorted(len(tok.encode(p)) for p in prompts[:200])
        meta.update({"seconds": round(time.time() - t0), "prompt_tokens_median_first200": lens[len(lens) // 2],
                     "prompt_tokens_max_first200": lens[-1]})
        scores = unflatten(vals)
        name = mode + (("_" + args.tag) if args.tag else "")
        C.save_scores(name, scores, meta)
        m, _ = C.metrics(issues, scores)
        print(f"[{name}] {C.fmt(m)} | {meta['seconds']}s | prompt tokens median {meta['prompt_tokens_median_first200']}"
              f" max {meta['prompt_tokens_max_first200']} | " + ", ".join(f"{k}={v}" for k, v in meta.items()
                                                                       if k in ("missing_letter_logprobs", "unparsed_samples")), flush=True)
        if mode == "sc_full":
            print("example chain:", llm.generate([prompts[0]], __import__("vllm").SamplingParams(max_tokens=384, temperature=0.7,
                  seed=1))[0].outputs[0].text[:1200], flush=True)


if __name__ == "__main__":
    main()
