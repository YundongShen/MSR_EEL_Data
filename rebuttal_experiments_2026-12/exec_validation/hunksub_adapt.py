"""Mechanically adapted hunk substitution (2026-12-10), for the substitutions that failed FAIL_TO_PASS at a location the
tests need (its ablation fails).  The generated hunk is kept as written; only its surroundings are made compatible:
  1. companions: the other hunks of the same generated sample (retained and Tier-3, same issue, same "sample") go in
     with it; the reference hunks matched to / overlapping any of them are removed (the reference patch only fills the
     locations the generator did not edit).  A companion that collides with a kept reference edit is left out.
  2. imports: a name reported missing by the failed run (NameError / "cannot import name") that is imported by an
     added line of the sample or of the reference patch, or is a standard-library module, gets that import line,
     inserted after the file's last top-level import.
  3. renaming: a name the tests call (AttributeError "has no attribute 'X'" / "cannot import name 'X'" / "unexpected
     keyword argument 'X'") that the reference patch adds, while the generated hunks add a new identifier Y in the
     same role (def / class / keyword parameter / self.attribute) not present in the base file or the reference
     patch, with difflib similarity >= 0.5: Y is renamed to X in the generated lines.
Each step is recorded per variant.  The logic of the generated lines is not touched.
COMP selects the companions (2026-12-10, second pass; adding every hunk of the sample also brings in its mistakes):
  all       every other hunk of the sample (first pass)              kind ad<sub>  -> tasks_hunksub_adapt.jsonl
  retained  only the sample's retained (Tier 1/2) hunks              kind ar<sub>  -> tasks_hunksub_adapt_retained.jsonl
  none      no companions, imports / renaming only                   kind an<sub>  -> tasks_hunksub_adapt_none.jsonl
A variant whose patch equals one already built (earlier mode, or another hunk of the same sample) is not run again;
hunksub_adapt_map[_COMP].jsonl lists, for EVERY adapted hunk, the md5 of its patch, so hunksub_summary.py joins each
hunk to the run of an identical patch.  MAP_ONLY=1 writes only that map (tasks / ids files untouched).
    COMP=all|retained|none python hunksub_adapt.py  -> tasks_hunksub_adapt[_COMP].jsonl + hunksub_adapt[_COMP]_ids*.txt
                                                       + hunksub_adapt_map[_COMP].jsonl
"""
import os
import difflib
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import hunksub_prepare as H

E = H.E
STDLIB = set(getattr(sys, "stdlib_module_names", ()))
COMP = os.environ.get("COMP", "all")
TAG = ("_" + os.environ["TAG"]) if os.environ.get("TAG") else ""  # TAG=trval: train+val run (tasks_hunksub_trval.jsonl, results/hunksub_trval_*.jsonl)
SUFFIX = TAG + ("" if COMP == "all" else "_" + COMP)
PREFIX = {"all": "ad", "retained": "ar", "none": "an"}[COMP]
ROLE = [r"def\s+(\w+)", r"class\s+(\w+)", r"self\.(\w+)\s*=", r"[(,]\s*(\w+)\s*=", r"^\s*(\w+)\s*="]


def failed_names(iid, kind):
    out = (E / f"runlogs/hunksub/{iid}.{kind}.test_output.txt").read_text(errors="replace").split("+ git checkout", 1)[-1]
    missing = {x for t in re.findall(r"name '(\w+)' is not defined|cannot import name '(\w+)'", out) for x in t if x}
    called = set(re.findall(r"has no attribute '(\w+)'|unexpected keyword argument '(\w+)'|cannot import name '(\w+)'", out))
    called = {x for t in called for x in t if x}
    return missing, called


def new_idents(lines, base_text, gold_text):
    out = set()
    for l in lines:
        for p in ROLE:
            for y in re.findall(p, l):
                if not re.search(rf"\b{y}\b", base_text) and not re.search(rf"\b{y}\b", gold_text):
                    out.add(y)
    return out


def main():
    hf = {json.loads(l)["instance_id"]: json.loads(l) for l in open(E / "swebench_test_hf.jsonl")}
    tasks = {json.loads(l)["instance_id"]: json.loads(l) for l in open(E / f"tasks_hunksub{TAG}.jsonl")}
    rows = [json.loads(l) for f in sorted(E.glob(f"results/hunksub{TAG}_[0-9]*.jsonl" if TAG else "results/hunksub_[0-7].jsonl"))
            for l in open(f) if l.strip()]
    rows = [r for r in rows if "error" not in r]  # failed sandbox builds were retried; keep the real runs
    abl = {(r["instance_id"], r["kind"]): r for r in rows if r["kind"].startswith("abl")}
    fail = [r for r in rows if r["kind"].startswith("sub") and not r.get("f2p_all_pass")
            and abl.get((r["instance_id"], r.get("ablation")), {}).get("f2p_all_pass") is False]
    test = {r["instance_id"] for r in fail}
    src, hunks = {}, defaultdict(list)  # hunks[(iid, sample)] = [hunk dict]
    for l in open(H.P / "data/cache/haiku_generations.jsonl"):
        r = json.loads(l)
        if r.get("instance_id") in test:
            src[r["instance_id"]] = r["source_files"]
    for name, key in (("llm_t12_hunks.jsonl", "llm_t12_hunks"), ("tier3_hunks.jsonl", "tier3_hunks")):
        for l in open(H.R / name):
            r = json.loads(l)
            if r["instance_id"] in test:
                for h in r[key]:
                    hunks[(r["instance_id"], int(h["sample"]))].append(h)
    st = Counter()
    out = defaultdict(list)
    done = set()  # patches already built by earlier modes
    amap = []
    for m in ("all", "retained", "none"):
        if m == COMP:
            break
        f = E / ("tasks_hunksub_adapt" + TAG + ("" if m == "all" else "_" + m) + ".jsonl")
        if f.exists():
            done |= {(t["instance_id"], v["patch"]) for t in map(json.loads, open(f)) for v in t["variants"]}
    for s in fail:
        iid = s["instance_id"]
        files = {p: t.split("\n") for p, t in src[iid].items()}
        gold, verbatim = [], []
        for path, text, hs in H.gold_sections(hf[iid]["patch"]):
            if path is None or path not in files:
                verbatim.append(text); continue
            for h in hs:
                s0, body = H.parse_hunk(h)
                gold.append((len(gold), path, s0, H.edits(files[path], s0, body)))
        gold_add = "\n".join(l[1:] for l in hf[iid]["patch"].split("\n") if l.startswith("+"))
        # the generated hunk itself first, then its companions
        own = []
        for h in [x for x in hunks[(iid, s["sample"])]]:
            if h["filepath"] not in files:
                continue
            if COMP == "retained" and h.get("tier_label") not in (1, 2, "1", "2"):
                continue  # the substituted hunk itself is retained, so it stays
            text = "\n".join(l for l in h["hunk_diff"].split("\n") if l != "+=======")
            s0, body = H.parse_hunk(text)
            e = H.edits(files[h["filepath"]], s0, body)
            if e:
                own.append((h, h["filepath"], s0, e, [t for op, t in body if op == "+"]))
        me = [o for o in own if o[1] == s["filepath"] and o[2] == s["old_start_line"]]
        if not me:
            st["generated hunk not found in its sample"] += 1
            continue
        if COMP == "none":
            own = [me[0]]
        steps = []
        missing, called = failed_names(iid, s["kind"])
        # 3. renaming (applied to the generated lines before building)
        base_text = "\n".join(src[iid].values())
        added_lines = [t for o in own for t in o[4]]
        ren = {}
        for x in called:
            if not re.search(rf"\b{x}\b", gold_add) or re.search(rf"\b{x}\b", "\n".join(added_lines)):
                continue
            cand = sorted(new_idents(added_lines, base_text, gold_add),
                          key=lambda y: -difflib.SequenceMatcher(None, y, x).ratio())
            if cand and difflib.SequenceMatcher(None, cand[0], x).ratio() >= 0.5 and cand[0] not in ren:
                ren[cand[0]] = x
        if ren:
            steps.append("rename " + ",".join(f"{a}->{b}" for a, b in ren.items()))

        def rn(t):
            for a, b in ren.items():
                t = re.sub(rf"\b{a}\b", b, t)
            return t
        # 1. companions: remove reference hunks matched to / overlapping any generated hunk of the sample
        remove = set()
        for h, path, s0, e, _ in own:
            same = [g for g in gold if g[1] == path]
            near = min(same, key=lambda g: abs(g[2] - s0), default=None)
            if near is not None and abs(near[2] - s0) <= 20 and h.get("tier_label") in (1, 2, "1", "2"):
                remove.add(near[0])
            remove |= {g[0] for g in same if any(H.overlap(a, b) for a in e for b in g[3])}
        per_file = defaultdict(list)
        for g in gold:
            if g[0] not in remove:
                per_file[g[1]] += g[3]
        used = 0
        for h, path, s0, e, _ in sorted(own, key=lambda o: o is not me[0]):
            e2 = [(a, b, tuple(rn(t) for t in new)) for a, b, new in e]
            if any(H.overlap(x, y) for x in e2 for y in per_file[path]):
                st["companion left out: collides with a kept reference edit"] += 1
                continue
            per_file[path] += e2
            used += 1
        if used > 1:
            steps.append(f"companions {used - 1}")
        parts = list(verbatim)
        ok = True
        for path in sorted(set(per_file) | {g[1] for g in gold}):
            new = H.apply(files[path], per_file[path])
            if new is None:
                ok = False; break
            # 2. imports for missing names
            for n in sorted(missing):
                if any(re.search(rf"\b{n}\b", l) for l in new if re.match(r"\s*(import|from)\s", l)):
                    continue
                if not any(re.search(rf"\b{n}\b", l) for l in new):
                    continue
                pool = [t for o in own for t in o[4]] + gold_add.split("\n")
                imp = next((l.strip() for l in pool if re.match(r"\s*(import|from)\s", l) and re.search(rf"\b{n}\b", l)), None)
                if imp is None and n in STDLIB:
                    imp = f"import {n}"
                if imp is None:
                    continue
                last = max((i for i, l in enumerate(new) if re.match(r"(import|from)\s", l)), default=-1)
                new = new[:last + 1] + [imp] + new[last + 1:]
                steps.append(f"import {n}")
            parts.append(H.udiff(path, files[path], new))
        if not ok:
            st["could not build"] += 1
            continue
        if not steps:
            st["no adaptation applicable"] += 1
            continue
        patch = "".join(p for p in parts if p)
        amap.append({"instance_id": iid, "sub": s["kind"], "mode": COMP, "steps": steps,
                     "patch_md5": hashlib.md5(patch.encode()).hexdigest()})
        if (iid, patch) in done:
            st["same patch as an earlier mode"] += 1
            continue
        done.add((iid, patch))
        out[iid].append({"kind": PREFIX + s["kind"], "patch": patch, "steps": steps,
                         "tier": s["tier"], "sample": s["sample"], "verbatim_gold": s["verbatim_gold"],
                         "ablation": s["ablation"], "filepath": s["filepath"], "old_start_line": s["old_start_line"]})
        st["adapted variants"] += 1
        for x in steps:
            st["  step " + x.split()[0]] += 1
    with open(E / f"hunksub_adapt_map{SUFFIX}.jsonl", "w") as fh:
        for m in amap:
            fh.write(json.dumps(m) + "\n")
    if os.environ.get("MAP_ONLY") == "1":
        print("map only:", len(amap), "adapted hunks"); return
    with open(E / f"tasks_hunksub_adapt{SUFFIX}.jsonl", "w") as fh:
        for iid, vs in out.items():
            fh.write(json.dumps({"instance_id": iid, "variants": vs}) + "\n")
    ids = sorted(out, key=lambda i: -len(out[i]))
    nsh = int(os.environ.get("NSHARD", "4"))
    shards = [[] for _ in range(nsh)]; load = [0] * nsh
    for i in ids:
        k = load.index(min(load)); shards[k].append(i); load[k] += len(out[i])
    for k, s in enumerate(shards):
        (E / f"hunksub_adapt{SUFFIX}_ids{k}.txt").write_text(",".join(s) + "\n")
    print("failing informative substitutions:", len(fail), "| adapted variants:", sum(len(v) for v in out.values()),
          "| issues:", len(out), "| shard loads:", load)
    for k, v in st.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
