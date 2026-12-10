"""Semantic-direction judgement of the retained generated hunks (2026-12-10), a non-execution complement to the
hunk-substitution tests (hunksub_prepare.py / run_hunksub.py).

For every substitution variant: Qwen2.5-Coder-32B-Instruct reads the issue, the maintainer's change at that location
(the reference hunk(s) R(h) the substitution removed) and the generated hunk, and answers A (same fix direction), B
(partly) or C (different / wrong direction), told to ignore naming, formatting, style, comments, message wording and
helper code the generator could not see.  Score = next-token probabilities of A/B/C (greedy, 1 token).
This is a judged agreement, NOT a test result; it is reported separately, with its agreement against the test outcome
of the same hunks (a check of the judge) and on the hunks that copy the reference verbatim.
    vllm_env/bin/python hunk_judge.py --model <Qwen2.5-Coder-32B-Instruct> -> results/hunk_judge.jsonl
"""
import argparse
import json
import math
from pathlib import Path

import hunksub_prepare as H

E = H.E
PROMPT = """A GitHub issue was fixed by the project's maintainers.

### Issue
{issue}

### Maintainers' change at one location of the fix
```diff
{ref}
```

### Change proposed by an automated tool at the same location
The tool saw only part of the code base, so it may use other names, helper code it had to invent, other message
texts or another code style.
```diff
{gen}
```

Ignore differences in naming, formatting, code style, comments, error-message wording, and helper code the tool could
not see.  Does the proposed change modify the code in the same direction as the maintainers' change, i.e. does it
implement the same fix idea at this location?
A = yes, same fix direction
B = partly (right place and partly the same idea, but incomplete or partly different)
C = no, a different or wrong change
Answer with a single letter: A, B or C."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(E / "results/hunk_judge.jsonl"))
    ap.add_argument("--tasks", default=str(E / "tasks_hunksub.jsonl"))
    ap.add_argument("--dry-run", action="store_true", help="build the prompts only (no model)")
    args = ap.parse_args()
    hf = {json.loads(l)["instance_id"]: json.loads(l) for l in open(E / "swebench_test_hf.jsonl")}
    gen_text = {}
    for l in open(H.R / "llm_t12_hunks.jsonl"):
        r = json.loads(l)
        for h in r["llm_t12_hunks"]:
            gen_text[(r["instance_id"], h["filepath"], int(h["sample"]), str(h["hunk_id"]))] = h["hunk_diff"]
    items = []
    for l in open(args.tasks):
        t = json.loads(l)
        iid = t["instance_id"]
        gold = []
        for path, text, hs in H.gold_sections(hf[iid]["patch"]):
            if path is None:
                continue
            gold += [(path, h) for h in hs]
        removed = {v["kind"]: v["removed"] for v in t["variants"] if v["kind"].startswith("abl")}
        for v in t["variants"]:
            if not v["kind"].startswith("sub"):
                continue
            g = gen_text.get((iid, v["filepath"], v["sample"], str(v["hunk_id"])))
            ref = "\n".join(f"--- a/{gold[i][0]}\n{gold[i][1].rstrip()}" for i in removed[v["ablation"]] if i < len(gold))
            if g is None or not ref:
                continue
            gen = f"--- a/{v['filepath']}\n" + "\n".join(x for x in g.split("\n") if x != "+=======").rstrip()
            items.append({"instance_id": iid, "kind": v["kind"], "tier": v["tier"], "sample": v["sample"],
                          "verbatim_gold": v["verbatim_gold"],
                          "msg": PROMPT.format(issue=hf[iid]["problem_statement"][:4000], ref=ref[:6000], gen=gen[:6000])})
    if args.limit:
        items = items[:args.limit]
    if args.dry_run:
        print(len(items), "items; verbatim", sum(i["verbatim_gold"] for i in items), "\n", items[0]["msg"][-1800:])
        return
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, tensor_parallel_size=1, dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=0.92, seed=42)
    tok = llm.get_tokenizer()
    ids = [tok.encode(x, add_special_tokens=False)[0] for x in ("A", "B", "C")]
    prompts = [tok.apply_chat_template([{"role": "user", "content": it["msg"]}], tokenize=False, add_generation_prompt=True)
               for it in items]
    outs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20, allowed_token_ids=ids))
    with open(args.out, "w") as fh:
        for it, o in zip(items, outs):
            lp = o.outputs[0].logprobs[0]
            p = [math.exp(lp[i].logprob) if i in lp else 0.0 for i in ids]
            z = sum(p) or 1.0
            p = [x / z for x in p]
            it = {k: v for k, v in it.items() if k != "msg"}
            fh.write(json.dumps({**it, "pA": p[0], "pB": p[1], "pC": p[2], "label": "ABC"[p.index(max(p))]}) + "\n")
    print(f"judged {len(items)} hunks -> {args.out}")


if __name__ == "__main__":
    main()
