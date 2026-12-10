"""Lenient re-extraction of Haiku's SEARCH/REPLACE answers into patches (2026-12-10), for a lenient execution level.

The released patch of an issue is the strict extraction of Haiku's raw answer (data/cache/haiku_generations.jsonl,
run of 2026-05-12): a block whose SEARCH text is not found verbatim, or that has no "FILE:" line, is dropped, and a
doubled "=======" separator ends up as a code line.  This script re-reads the same raw answer with the tolerance of
common SEARCH/REPLACE appliers (e.g. aider), changing nothing the model wrote:
  * "FILE:" may stand inside the SEARCH part (the requested format) or on the line before "<<<<<<< SEARCH";
    a block without it is assigned to the one given source file that contains its SEARCH text (else dropped);
  * lines that are exactly "=======" left over from a doubled separator are removed from the replacement;
  * SEARCH text is matched verbatim first, else line by line ignoring leading/trailing whitespace and blank lines;
    with a constant indentation offset, the replacement is shifted by the same offset;
  * blocks are applied in order to the file as already edited; a block that still does not match is dropped.
The given source files are the full base-commit files (gold context sits at the gold line numbers in 2233/2270).
    python lenient_extract.py  -> tasks_lenient_extract.jsonl (test split, only tasks whose patch changes) + report
"""
import difflib
import json
import re
from collections import Counter
from pathlib import Path

E = Path(__file__).resolve().parent
GEN = E.parent / "data/cache/haiku_generations.jsonl"
# same block regex as scripts/generate_candidates.py (_SR_NO_FILE without its "(?!FILE:)"): a "FILE:" first line of
# the SEARCH part is split off below, as _SR_WITH_FILE does
BLOCK = re.compile(r"<<<<<<< SEARCH\s*\n(.*?)=======\n(.*?)>>>>>>> REPLACE", re.DOTALL)


def _fuzzy_find(haystack, needle):
    """verbatim copy of data/patch_generator._fuzzy_find (exact, then trailing whitespace ignored)"""
    if needle in haystack:
        return haystack.index(needle)

    def _strip_trailing(s):
        return "\n".join(line.rstrip() for line in s.splitlines())

    norm_hay = _strip_trailing(haystack)
    norm_need = _strip_trailing(needle)
    if norm_need in norm_hay:
        pre_lines = norm_hay[: norm_hay.index(norm_need)].count("\n")
        orig_lines = haystack.splitlines()
        if pre_lines < len(orig_lines):
            return sum(len(l) + 1 for l in orig_lines[:pre_lines])
    return None


def indent(s):
    return len(s) - len(s.lstrip(" "))


def find_tolerant(text, search):
    """(start, end) line span in text matching search line by line, ignoring whitespace and blank lines; plus offset."""
    fl = text.split("\n")
    sl = [l for l in search.split("\n") if l.strip()]
    if not sl:
        return None
    idx = [i for i, l in enumerate(fl) if l.strip()]
    want = [l.strip() for l in sl]
    for k in range(len(idx) - len(want) + 1):
        if all(fl[idx[k + j]].strip() == want[j] for j in range(len(want))):
            return idx[k], idx[k + len(want) - 1], indent(fl[idx[k]]) - indent(sl[0])
    return None


def apply_block(text, search, replace):
    if search and search in text:
        return text.replace(search, replace, 1), "exact"
    hit = find_tolerant(text, search)
    if hit is None:
        return None, "no match"
    a, b, off = hit
    rl = replace.split("\n")
    if off > 0:
        rl = [(" " * off + l) if l.strip() else l for l in rl]
    elif off < 0:
        rl = [l[min(-off, indent(l)):] for l in rl]
    fl = text.split("\n")
    return "\n".join(fl[:a] + rl + fl[b + 1:]), "tolerant"


def blocks(raw):
    for m in BLOCK.finditer(raw):
        s, r, path = m.group(1), m.group(2), None
        if s.startswith("FILE:"):
            path, _, s = s.partition("\n")
            path = path[5:].strip()
        r = "".join(l for l in r.splitlines(True) if l.rstrip("\n") != "=======")
        yield path, s, r


def resolve(path, src):
    if path in src:
        return path
    c = [k for k in src if k.endswith(path)]
    return c[0] if len(c) == 1 else None


def extract(raw, src):
    files, stats = {}, Counter()
    for path, s, r in blocks(raw):
        if path:
            p, how_f = resolve(path, src), ""
        else:  # as the original fallback: first source file containing the SEARCH text
            p = next((k for k in src if _fuzzy_find(src[k], s) is not None or find_tolerant(src[k], s)), None)
            how_f = ", file inferred"
        if p is None:
            stats["file unknown"] += 1
            continue
        new, how = apply_block(files.get(p, src[p]), s, r)
        stats[how + how_f] += 1
        if new is not None:
            files[p] = new
    out = []
    for p, new in files.items():
        d = difflib.unified_diff(src[p].splitlines(True), new.splitlines(True), "a/" + p, "b/" + p, n=3)
        out.append("".join(l if l.endswith("\n") else l + "\n\\ No newline at end of file\n" for l in d))
    return "".join(out), stats


def changed_lines(diff):
    return sorted(l for l in diff.split("\n") if l[:1] in "+-" and not l.startswith(("+++", "---")))


def main():
    tasks = {json.loads(l)["instance_id"]: json.loads(l) for l in open(E / "tasks_all.jsonl")}
    gen = {}
    for l in open(GEN):
        r = json.loads(l)
        if r.get("instance_id") in tasks and tasks[r["instance_id"]]["split"] == "test":
            gen[r["instance_id"]] = r
    tot, rep, ids = Counter(), Counter(), []
    with open(E / "tasks_lenient_extract.jsonl", "w") as fh:
        for iid, t in sorted(tasks.items()):
            if t["split"] != "test" or iid not in gen:
                continue
            patch, st = extract(gen[iid]["generation"]["raw_response"] or "", gen[iid]["source_files"])
            tot.update(st)
            if changed_lines(patch) == changed_lines(t["model_patch"]):
                rep["same as released"] += 1
                continue
            rep["empty released -> non-empty" if not t["model_patch"].strip() else
                "non-empty -> empty" if not patch.strip() else "changed"] += 1
            t = {**t, "model_patch_strict": t["model_patch"], "model_patch": patch, "lenient_stats": dict(st)}
            fh.write(json.dumps(t) + "\n")
            ids.append(iid)
    (E / "lenient_extract_ids.txt").write_text(",".join(ids) + "\n")
    print("test issues with a raw answer:", len(gen))
    print("blocks:", dict(tot))
    print("patch vs released:", dict(rep), "-> to run:", len(ids))


if __name__ == "__main__":
    main()
