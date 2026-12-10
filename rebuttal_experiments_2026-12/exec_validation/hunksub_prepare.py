"""Hunk-level execution check of the retained generated hunks (2026-12-10): hunk substitution into the reference patch.

Question: does a generated hunk do, at its location, what the maintainer's hunk does there?  The generator only saw
part of the code, so the rest of the fix is taken from the reference patch:
  sub_<k>  = reference patch with the reference hunk(s) R(h) removed and the generated hunk h inserted instead
  abl_<j>  = reference patch with the same R(h) removed and nothing inserted (control: if FAIL_TO_PASS still passes
             without R(h), that location is not needed by the tests and a passing sub_<k> says nothing)
  gold     = reference patch (environment check)
R(h) = the reference hunk matched to h by the dataset rule (same file, start line within 20 lines; nearest), plus any
reference hunk whose changed lines overlap h's.  Hunks are split into minimal edits (changed lines only) and applied
to the base-commit file (source_files of the generation record = full base files); "+=======" separator lines are
dropped from h (as in prepare_lenient.py).  h is flagged verbatim_gold when its changed lines equal those of R(h).
Retained hunks: generalization_rebuild/submit_1cdf6f2/llm_t12_hunks.jsonl, test split (splits.json), deduplicated per
issue on their edits.
    python hunksub_prepare.py  -> tasks_hunksub.jsonl (one line per issue, list of variants) + hunksub_ids*.txt
"""
import difflib
import json
import re
from collections import Counter
from pathlib import Path

E = Path(__file__).resolve().parent
P = E.parent
R = P / "generalization_rebuild/submit_1cdf6f2"
HDR = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def parse_hunk(text):
    """-> (old_start, old_lines, body) with body = [(op, line)] (op in ' -+')."""
    lines = text.split("\n")
    m = HDR.match(lines[0])
    body = []
    for l in lines[1:]:
        if l.startswith("\\"):
            continue
        if l == "":
            body.append((" ", ""))  # blank context line written without its leading space
        elif l[0] in " -+":
            body.append((l[0], l[1:]))
    while body and body[-1] == (" ", ""):  # trailing split artefact
        body.pop()
    return int(m.group(1)), body


def locate(fl, start, body):
    old = [t for op, t in body if op in " -"]
    if not old:
        return max(0, start - 1) if start else 0
    cands = [start - 1] + [start - 1 + d * s for d in range(1, 200) for s in (1, -1)]
    for i in cands:
        if 0 <= i <= len(fl) - len(old) and fl[i:i + len(old)] == old:
            return i
    so = [t.strip() for t in old]
    for i in cands:
        if 0 <= i <= len(fl) - len(old) and [t.strip() for t in fl[i:i + len(old)]] == so:
            return i
    return None


def edits(fl, start, body):
    """minimal edits [(a, b, new_lines)] replacing fl[a:b]; None if the hunk does not fit the file"""
    i = locate(fl, start, body)
    if i is None:
        return None
    out, cur = [], None
    for op, t in body:
        if op == " ":
            if cur:
                out.append(tuple(cur[:2]) + (tuple(cur[2]),)); cur = None
            i += 1
        else:
            if cur is None:
                cur = [i, i, []]
            if op == "-":
                cur[1] += 1; i += 1
            else:
                cur[2].append(t)
    if cur:
        out.append(tuple(cur[:2]) + (tuple(cur[2]),))
    return out


def overlap(e, f):
    (a1, b1, _), (a2, b2, _) = e, f
    if a1 == b1 and a2 == b2:
        return a1 == a2
    return a1 < b2 and a2 < b1 if (a1 != b1 and a2 != b2) else (a2 <= a1 < b2 if a1 == b1 else a1 <= a2 < b1)


def apply(fl, eds):
    eds = sorted(eds, key=lambda e: (e[0], e[1]))
    for x, y in zip(eds, eds[1:]):
        if overlap(x, y):
            return None
    out = list(fl)
    for a, b, new in reversed(eds):
        out[a:b] = list(new)
    return out


def udiff(path, old, new):
    d = difflib.unified_diff([l + "\n" for l in old], [l + "\n" for l in new], "a/" + path, "b/" + path, n=3)
    return "".join(d)


def gold_sections(patch):
    """[(path or None, verbatim_text, [hunk texts])] — path None = section kept verbatim (new/deleted/binary file)"""
    secs = re.split(r"(?m)^(?=diff --git )", patch)
    out = []
    for s in secs:
        if not s.strip():
            continue
        m = re.search(r"(?m)^--- a/(\S+)\n\+\+\+ b/(\S+)", s)
        if not m or "new file mode" in s or "deleted file mode" in s or m.group(1) != m.group(2):
            out.append((None, s, []))
            continue
        hunks = re.split(r"(?m)^(?=@@ )", s[s.index("\n@@") + 1:])
        out.append((m.group(1), s, [h for h in hunks if h.startswith("@@")]))
    return out


def changed(eds, fl):
    return sorted([("-", t) for a, b, _ in eds for t in fl[a:b]] + [("+", t) for _, _, new in eds for t in new])


def main():
    hf = {json.loads(l)["instance_id"]: json.loads(l) for l in open(E / "swebench_test_hf.jsonl")}
    import os  # SPLITS=train,val TAG=trval NSHARD=24 -> tasks_hunksub_trval.jsonl + hunksub_trval_ids*.txt (default: test, 8 shards, old names)
    sp = json.load(open(R / "splits.json"))
    test = set().union(*(sp[f"{s}_ids"] for s in os.environ.get("SPLITS", "test").split(",")))
    tag = ("_" + os.environ["TAG"]) if os.environ.get("TAG") else ""
    nsh = int(os.environ.get("NSHARD", "8"))
    src = {}
    for l in open(P / "data/cache/haiku_generations.jsonl"):
        r = json.loads(l)
        if r.get("instance_id") in test:
            src[r["instance_id"]] = r["source_files"]
    rows = [json.loads(l) for l in open(E / "results/test.jsonl")]
    env_bad = {r["instance_id"] for r in rows if r.get("kind") == "gold" and not r.get("resolved")} - \
              {r["instance_id"] for r in rows if r.get("kind") == "model" and r.get("resolved")}
    st = Counter()
    tasks = []
    for l in open(R / "llm_t12_hunks.jsonl"):
        r = json.loads(l)
        iid = r["instance_id"]
        if iid not in test or not r["llm_t12_hunks"] or iid not in hf:
            continue
        if iid in env_bad:
            st["issue skipped: environment problem"] += 1
            continue
        files = {p: t.split("\n") for p, t in src[iid].items()}
        gold = []  # (gid, path, start, edits)
        verbatim = []
        for path, text, hunks in gold_sections(hf[iid]["patch"]):
            if path is None or path not in files:
                verbatim.append(text)
                continue
            for h in hunks:
                s0, body = parse_hunk(h)
                e = edits(files[path], s0, body)
                if e is None:
                    st["gold hunk does not fit base file"] += 1
                    verbatim.append(None)
                gold.append((len(gold), path, s0, e))
        if None in verbatim or any(g[3] is None for g in gold):
            st["issue skipped: reference patch not reproducible on base files"] += 1
            continue

        def build(remove, extra_path=None, extra=()):
            parts = list(verbatim)
            for path in sorted({g[1] for g in gold} | ({extra_path} if extra_path else set())):
                eds = [e for g in gold if g[1] == path and g[0] not in remove for e in g[3]]
                if path == extra_path:
                    eds += list(extra)
                new = apply(files[path], eds)
                if new is None:
                    return None
                parts.append(udiff(path, files[path], new))
            return "".join(p for p in parts if p)

        variants = [{"kind": "gold", "patch": hf[iid]["patch"]}]
        abl = {}
        seen = set()
        for h in r["llm_t12_hunks"]:
            st["retained hunks"] += 1
            path = h["filepath"]
            if path not in files:
                st["hunk skipped: file not in base files"] += 1
                continue
            text = "\n".join(l for l in h["hunk_diff"].split("\n") if l != "+=======")
            s0, body = parse_hunk(text)
            e = edits(files[path], s0, body)
            if not e:
                st["hunk skipped: does not fit base file"] += 1
                continue
            key = (path, tuple(e))
            if key in seen:
                st["hunk duplicate (same edits as another sample)"] += 1
                continue
            seen.add(key)
            same_file = [g for g in gold if g[1] == path]
            near = min(same_file, key=lambda g: abs(g[2] - s0), default=None)
            rem = {g[0] for g in same_file if any(overlap(x, y) for x in e for y in g[3])}
            if near is not None and abs(near[2] - s0) <= 20:
                rem.add(near[0])
            if not rem:
                st["hunk skipped: no reference hunk within 20 lines"] += 1
                continue
            rk = tuple(sorted(rem))
            if rk not in abl:
                pa = build(set(rk))
                abl[rk] = f"abl_{len(abl)}"
                variants.append({"kind": abl[rk], "patch": pa, "removed": list(rk)})
            ps = build(set(rk), path, e)
            if ps is None:
                st["hunk skipped: overlaps a kept reference edit"] += 1
                continue
            vg = changed(e, files[path]) == changed([x for g in gold if g[0] in rk for x in g[3]], files[path])
            variants.append({"kind": f"sub_{len(seen) - 1}", "patch": ps, "ablation": abl[rk], "tier": int(h["tier_label"]),
                             "sample": int(h["sample"]), "hunk_id": h["hunk_id"], "filepath": path,
                             "old_start_line": s0, "verbatim_gold": vg})
            st["substitution variants"] += 1
            st[f"  tier {h['tier_label']}"] += 1
            st["  verbatim copy of the reference hunk"] += vg
        if len(variants) > 1:
            tasks.append({"instance_id": iid, "repo": r.get("repo") or hf[iid]["repo"], "variants": variants})
    with open(E / f"tasks_hunksub{tag}.jsonl", "w") as fh:
        for t in tasks:
            fh.write(json.dumps(t) + "\n")
    # 8 shards balanced on the number of variants
    shards = [[] for _ in range(nsh)]
    load = [0] * nsh
    for t in sorted(tasks, key=lambda t: -len(t["variants"])):
        k = load.index(min(load)); shards[k].append(t["instance_id"]); load[k] += len(t["variants"])
    for k, s in enumerate(shards):
        (E / f"hunksub{tag}_ids{k}.txt").write_text(",".join(s) + "\n")
    print("issues:", len(tasks), "| runs:", sum(len(t["variants"]) for t in tasks), "| shard loads:", load)
    for k, v in st.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
