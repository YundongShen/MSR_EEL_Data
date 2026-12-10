"""Human evaluation on the TEST split with the CORRECT survey (2026-12-10, user: the MSR_EEL_SUBMIT release copy
Data/Evaluation/Discussion is right; the hunks in the MSR_EEL_Data exp5_survey copy were pasted in the wrong places).
Every labelled test-split hunk is a candidate of the main 82-issue evaluation (strong_baselines/cands_test.jsonl), so the
scores of the main runs (strong_baselines/scores_<method>.json) are used as they are: no re-scoring.
Label = median of the 3 engineer votes (retain 2 / not certain 1 / reject 0); 'not certain' hunks are left out.
  keep/drop agreement : per issue the k top-scored hunks are 'keep', k = number the engineers kept (all issues)
  PSR                 : issues with both kept and rejected hunks where every kept hunk scores above every rejected one
  pairwise            : share of (kept, rejected) pairs of the same issue ordered correctly (ties count 1/2)
  nDCG@k              : engineers' keep = gain 1, k = number kept (mixed issues)
    python human_vs_mainrun.py  -> stdout (saved as summary.txt)
"""
import collections, csv, json, math, random, re
G = "/proj/test_extender/ICLR/EditBoundaryDetection/generalization_rebuild"
R = G + "/repo_MSR_EEL_SUBMIT/Data/Evaluation/Discussion/"
test = set(json.load(open(G + "/submit_1cdf6f2/splits.json"))["test_ids"])
tmap = {r["task_id"]: r["swebench_instance_id"] for r in csv.DictReader(open(R + "task_id_mapping.csv"))}
code = {"retain": 2, "not certain": 1, "reject": 0}
votes = collections.defaultdict(list)
for r in csv.DictReader(open(R + "labels.csv")):
    votes[(tmap[r["task_id"]], r["hunk_id"])].append(code[r["label"]])
assert all(len(v) == 3 for v in votes.values())
cands = {json.loads(l)["instance_id"]: json.loads(l) for l in open(G + "/strong_baselines/cands_test.jsonl")}
norm = lambda s: "\n".join(x.rstrip() for x in s.splitlines()).strip("\n")
chg = lambda s: tuple(l for l in norm(s).split("\n") if l[:1] in "+-" and not l.startswith(("+++", "---")))
iss = collections.defaultdict(list)  # iid -> [(hunk id, cand index, label, tier)]
st = collections.Counter()
for line in open(R + "survey_hunks.jsonl"):
    r = json.loads(line)
    iid = r["instance_id"]
    assert tmap[r["task_id"]] == iid
    if iid not in test:
        continue
    for h in r["hunks"]:
        diff = h["header"] + "\n" + "\n".join(h["lines"])
        own = [j for j, x in enumerate(cands[iid]["cands"]) if x["from_issue"] == iid]
        hit = [j for j in own if norm(cands[iid]["cands"][j]["hunk"]["hunk_diff"]) == norm(diff)] or \
              [j for j in own if chg(cands[iid]["cands"][j]["hunk"]["hunk_diff"]) == chg(diff) and chg(diff)]
        assert hit, (iid, h["id"])
        st["exact diff" if norm(cands[iid]["cands"][hit[0]]["hunk"]["hunk_diff"]) == norm(diff) else "same changed lines"] += 1
        lab = sorted(votes[(iid, h["id"])])[1]
        st[{2: "keep", 1: "not certain", 0: "drop"}[lab]] += 1
        if lab != 1:
            iss[iid].append((h["id"], hit[0], "keep" if lab == 2 else "drop", cands[iid]["cands"][hit[0]]["tier"]))
mixed = {i: v for i, v in iss.items() if {x[2] for x in v} == {"keep", "drop"}}
print(f"test-split labelled hunks: {sum(st[k] for k in ('keep', 'drop', 'not certain'))} in {len(iss)} issues "
      f"(keep {st['keep']}, drop {st['drop']}, not certain {st['not certain']} left out); matched to main-run candidates: "
      f"exact diff {st['exact diff']}, same changed lines {st['same changed lines']}")
print(f"issues with both keep and drop: {len(mixed)} ({sum(map(len, mixed.values()))} hunks, "
      f"{sum(sum(x[2] == 'keep' for x in v) * sum(x[2] == 'drop' for x in v) for v in mixed.values())} pairs)")
print("engineer label x dataset tier:", dict(collections.Counter((x[2], 'T1/T2' if x[3] in (1, 2) else 'T3') for v in iss.values() for x in v)))


def metr(sc, rng=None):
    corr = tot = 0
    for iid, v in iss.items():
        k = sum(x[2] == "keep" for x in v)
        rank = sorted(v, key=lambda x: (-sc(iid, x[1]), rng.random() if rng else 0))
        corr += sum((x[2] == "keep") == (r < k) for r, x in enumerate(rank)); tot += len(v)
    psr = ok = n = 0; nd = []
    for iid, v in mixed.items():
        keep = [sc(iid, x[1]) for x in v if x[2] == "keep"]; drop = [sc(iid, x[1]) for x in v if x[2] == "drop"]
        psr += min(keep) > max(drop)
        for a in keep:
            for b in drop:
                n += 1; ok += (a > b) + .5 * (a == b)
        rank = sorted(v, key=lambda x: -sc(iid, x[1])); k = len(keep)
        nd.append(sum((x[2] == "keep") / math.log2(r + 2) for r, x in enumerate(rank[:k])) / sum(1 / math.log2(r + 2) for r in range(k)))
    return corr, tot, psr, len(mixed), ok / n, sum(nd) / len(nd)


names = [("eel", "EEL"), ("ce_full", "Cross-Encoder full input (ce_full)"), ("cross_encoder", "Cross-Encoder (Table V)"),
         ("coderanker", "CodeRanker"), ("bm25", "BM25"), ("codebert-base", "CodeBERT"), ("graphcodebert-base", "GraphCodeBERT"),
         ("unixcoder-base", "UniXCoder"), ("codet5", "CodeT5+"), ("codesage_multiview", "CodeSage (EEL inputs)"),
         ("req_only", "REQ-only"), ("sc_full", "LLM self-consistency (Qwen-32B)"), ("judge_full", "LLM judge full (Qwen-32B)"),
         ("judge_req", "LLM judge REQ (Qwen-32B)"), ("verifier", "LLM verifier"), ("llm4pc", "LLM4PC"), ("appt", "APPT"),
         ("quatrain", "Quatrain"), ("tian20", "Tian et al. 2020")]
print(f"\n{'method':<36} keep/drop agreement   PSR (mixed)   pairwise  nDCG@k")
rows = {}
for f, lab in names:
    try:
        s = json.load(open(f"{G}/strong_baselines/scores_{f}.json"))["scores"]
    except FileNotFoundError:
        continue
    c, t, p, pn, pw, nd = metr(lambda iid, j: s[iid][j])
    rows[lab] = (c, t)
    print(f"{lab:<36} {c}/{t} = {c / t:.3f}       {p}/{pn}          {pw:.3f}     {nd:.3f}")
c, t, p, pn, pw, nd = metr(lambda iid, j: 1.0 if cands[iid]["cands"][j]["tier"] in (1, 2) else 0.0)
print(f"{'Dataset label (T1/T2 above T3)':<36} {c}/{t} = {c / t:.3f}       {p}/{pn}          {pw:.3f}     {nd:.3f}")
acc = [0.0] * 4; N = 2000; rng = random.Random(0)
for _ in range(N):
    z = {}
    c, t, p, pn, pw, nd = metr(lambda iid, j: z.setdefault((iid, j), rng.random()))
    acc = [acc[0] + c / t, acc[1] + p / pn, acc[2] + pw, acc[3] + nd]
print(f"{'Random ranking (expected)':<36} {acc[0] / N:.3f}               {acc[1] / N:.3f}         {acc[2] / N:.3f}     {acc[3] / N:.3f}")
fnh = lambda iid, j: 1.0 if re.match(r"@@ [^@]+ @@ ?\S", cands[iid]["cands"][j]["hunk"]["hunk_diff"].split("\n", 1)[0]) else 0.0
c, t, p, pn, pw, nd = metr(fnh)
print(f"{'Format only (@@ function name = keep)':<36} {c}/{t} = {c / t:.3f}       {p}/{pn}          {pw:.3f}     {nd:.3f}")


def calls(sc):
    out = {}
    for iid, v in iss.items():
        k = sum(x[2] == "keep" for x in v)
        for r, x in enumerate(sorted(v, key=lambda x: -sc(iid, x[1]))):
            out[(iid, x[0])] = (x[2] == "keep") == (r < k)
    return out


def binom(w, l):
    n = w + l
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)


e = json.load(open(f"{G}/strong_baselines/scores_eel.json"))["scores"]
ce = calls(lambda iid, j: e[iid][j])
print("\nPaired per hunk, EEL vs other (keep/drop call; exact two-sided sign test on discordant hunks):")
for f, lab in names[1:] + [(None, "Dataset label (T1/T2 above T3)")]:
    if f is None:
        s = None; co = calls(lambda iid, j: 1.0 if cands[iid]["cands"][j]["tier"] in (1, 2) else 0.0)
    else:
        try:
            s = json.load(open(f"{G}/strong_baselines/scores_{f}.json"))["scores"]
        except FileNotFoundError:
            continue
        co = calls(lambda iid, j: s[iid][j])
    w = sum(ce[k] and not co[k] for k in ce); l = sum(co[k] and not ce[k] for k in ce)
    print(f"  {lab:<36} EEL right/other wrong {w:>2}  EEL wrong/other right {l:>2}  p={binom(w, l):.3f}")
