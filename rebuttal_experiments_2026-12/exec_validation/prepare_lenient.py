"""Lenient variant of the test-split patches (2026-12-10): remove the stray SEARCH/REPLACE separator lines.

Haiku answered in SEARCH/REPLACE blocks; in some blocks it wrote the separator "=======" twice, and the extraction kept
the second one as an added code line ("+=======" in the diff, a SyntaxError when the module is imported).  This drops
every added line that is exactly "=======" (all 25 such lines in the test split sit between code lines, none is an RST
underline; indented "========" docstring underlines are not touched), recounts the hunk headers and drops a hunk that
has no change left.  Everything else in the patch is unchanged.
    python prepare_lenient.py   -> tasks_lenient.jsonl (only the test-split tasks whose patch changed) + lenient_ids.txt
"""
import json, re
from pathlib import Path

E = Path(__file__).resolve().parent
HDR = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


def clean(patch):
    out, hunk = [], None

    def flush():
        if hunk is None:
            return
        hdr, body = hunk
        if not any(l.startswith(("+", "-")) for l in body):
            return  # nothing left to change
        m = HDR.match(hdr)
        old = sum(1 for l in body if l[:1] in " -")
        new = sum(1 for l in body if l[:1] in " +")
        out.append(f"@@ -{m.group(1)},{old} +{m.group(3)},{new} @@{m.group(5)}")
        out.extend(body)

    lines = patch.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]  # the final newline is not a line (counting it broke the last hunk header)
    for line in lines:
        if line.startswith("@@"):
            flush(); hunk = (line, [])
        elif line.startswith("--- ") or line.startswith("+++ ") or line.startswith("diff "):
            flush(); hunk = None; out.append(line)
        elif hunk is not None:
            if line == "+=======":
                continue
            hunk[1].append(line)
        else:
            out.append(line)
    flush()
    s = "\n".join(out)
    return s if s.endswith("\n") else s + "\n"


n = 0
with open(E / "tasks_lenient.jsonl", "w") as fh:
    ids = []
    for l in open(E / "tasks_all.jsonl"):
        t = json.loads(l)
        if t["split"] != "test" or "\n+=======\n" not in t["model_patch"]:
            continue
        t["model_patch_strict"] = t["model_patch"]
        t["model_patch"] = clean(t["model_patch"])
        assert "\n+=======\n" not in t["model_patch"]
        fh.write(json.dumps(t) + "\n"); ids.append(t["instance_id"]); n += 1
(E / "lenient_ids.txt").write_text(",".join(ids) + "\n")
print(n, "patches cleaned:", ids)
