"""Build the execution-validation task list (one task per issue).

Patch under test = the issue's original generated patch, i.e. `generation.extracted_diff` in
MSR_EEL_SUBMIT Data/eel_dataset/haiku_generations.jsonl.gz (the release has exactly one full patch per issue;
hunks of later samples exist only as single hunks, not as full patches, so they cannot be executed).

Provenance flag `genuine_same`: True if that patch is identical (whitespace-normalised) to the patch in the genuine
Haiku run of 2026-05-12 (EditBoundaryDetection/data/cache/haiku_generations.jsonl), False if it differs, None if the
genuine file has no patch for the issue.

SWE-bench fields needed by the harness (version, environment_setup_commit, FAIL_TO_PASS, PASS_TO_PASS, test_patch)
come from princeton-nlp/SWE-bench test split at the revision recorded in Data/swebench/README.md.

Outputs (in exec_validation/): swebench_test_hf.jsonl, tasks_all.jsonl, prepare_report.json
"""
import gzip
import json
from collections import Counter
from pathlib import Path

P = Path("/proj/test_extender/ICLR/EditBoundaryDetection")
REL = P / "generalization_rebuild/repo_MSR_EEL_SUBMIT/Data"
GENUINE = P / "data/cache/haiku_generations.jsonl"
OUT = P / "exec_validation"
REV = "e48e2bd1e9fecd5bbd641e9414ac59da9f2e69f6"
PATCH_KEYS = ("extracted_diff", "model_patch", "diff", "patch")


def find_key(o, key):
    if isinstance(o, dict):
        if isinstance(o.get(key), str):
            return o[key]
        for v in o.values():
            r = find_key(v, key)
            if r is not None:
                return r
    elif isinstance(o, list):
        for v in o:
            r = find_key(v, key)
            if r is not None:
                return r
    return None


def shape(o, depth=0):
    if depth > 3:
        return "..."
    if isinstance(o, dict):
        return {k: shape(v, depth + 1) for k, v in o.items()}
    if isinstance(o, list):
        return [shape(o[0], depth + 1)] if o else []
    return type(o).__name__


def norm(s):
    return "\n".join(line.rstrip() for line in (s or "").strip().splitlines())


def changes(diff):
    """Multiset of changed lines (+/-), ignoring context, file headers and @@ lines."""
    return Counter(line.rstrip() for line in (diff or "").splitlines()
                   if line[:1] in "+-" and not line.startswith(("+++", "---")))


def share_in(a, b):
    """Share of a's changed lines that also occur among b's changed lines (None if a has none)."""
    ca, cb = changes(a), changes(b)
    n = sum(ca.values())
    return round(sum((ca & cb).values()) / n, 4) if n else None


def main():
    from datasets import load_dataset

    ds = load_dataset("princeton-nlp/SWE-bench", split="test", revision=REV)
    sweb = {r["instance_id"]: dict(r) for r in ds}
    with open(OUT / "swebench_test_hf.jsonl", "w") as fh:
        for r in sweb.values():
            fh.write(json.dumps(r) + "\n")
    print(f"SWE-bench test split @ {REV[:7]}: {len(sweb)} instances")

    rel = {}
    with gzip.open(REL / "eel_dataset/haiku_generations.jsonl.gz", "rt") as fh:
        for line in fh:
            d = json.loads(line)
            rel[d["instance_id"]] = d
    print(f"released generations: {len(rel)} records")

    genuine, gkey, first = {}, None, None
    with open(GENUINE) as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            if first is None:
                first = d
                print("genuine file, structure of first record:", json.dumps(shape(d))[:1500])
                for k in PATCH_KEYS:
                    if find_key(d, k) is not None:
                        gkey = k
                        break
                print("genuine patch key:", gkey)
            iid = d.get("instance_id") or find_key(d, "instance_id")
            genuine[iid] = find_key(d, gkey) if gkey else None
    print(f"genuine generations: {len(genuine)} records")

    splits = json.load(open(REL / "eel_dataset/splits.json"))
    split_of = {i: s for s in ("train", "val", "test") for i in splits[f"{s}_ids"]}

    cnt = Counter()
    with open(OUT / "tasks_all.jsonl", "w") as fh:
        for iid, d in rel.items():
            patch = (d.get("generation") or {}).get("extracted_diff") or ""
            g = genuine.get(iid)
            same = None if not g else (norm(g) == norm(patch))
            gold = sweb.get(iid, {}).get("patch", "")
            t = {
                "instance_id": iid,
                "repo": d["repo"],
                "split": split_of.get(iid),
                "model_patch": patch if patch.endswith("\n") or not patch else patch + "\n",
                "genuine_same": same,
                "genuine_same_changes": None if not g else changes(g) == changes(patch),
                "released_lines_in_gold": share_in(patch, gold),
                "genuine_lines_in_gold": share_in(g, gold) if g else None,
                "in_swebench": iid in sweb,
                "n_merged_hunks": len(d.get("merged_hunks", [])),
            }
            cnt[(t["split"], "empty" if not patch.strip() else "patch", same, t["in_swebench"])] += 1
            fh.write(json.dumps(t) + "\n")
    tasks = [json.loads(l) for l in open(OUT / "tasks_all.jsonl")]
    print("changed-line comparison (non-empty released patches):")
    for split in ("test", "all"):
        ts = [t for t in tasks if t["model_patch"].strip() and (split == "all" or t["split"] == split)]
        for grp in (True, False):
            g = [t for t in ts if t["genuine_same"] is grp]
            if not g:
                continue
            sc = sum(t["genuine_same_changes"] is True for t in g)
            rl = [t["released_lines_in_gold"] for t in g if t["released_lines_in_gold"] is not None]
            gl = [t["genuine_lines_in_gold"] for t in g if t["genuine_lines_in_gold"] is not None]
            full = sum(x >= 0.999 for x in rl)
            print(f"  {split:<5} genuine_same={grp!s:<5} n={len(g):>5}  same changed lines as genuine: {sc:>5}  "
                  f"mean share of released lines in gold patch: {sum(rl) / max(1, len(rl)):.3f} "
                  f"(100% in gold: {full})  genuine: {sum(gl) / max(1, len(gl)):.3f}")
    rep = {"|".join(map(str, k)): v for k, v in sorted(cnt.items(), key=str)}
    print("tasks by split|patch|genuine_same|in_swebench:")
    for k, v in rep.items():
        print(f"  {k}: {v}")
    json.dump({"counts": rep, "genuine_patch_key": gkey}, open(OUT / "prepare_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
