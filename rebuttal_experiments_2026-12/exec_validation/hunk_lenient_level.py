"""Lenient hunk level (2026-12-10, user: format / naming problems do not count, a roughly right fix counts):
  OK = target tests pass (H1), or the target tests fail ONLY for a format / naming / interface reason the generator could
  not see (SyntaxError/IndentationError, NameError/ImportError, AttributeError, argument signature, message wording, patch
  not applied) AND the judge says same fix direction (A or B).  Failure cause = first match in the run log of the
  substitution (runlogs/hunksub/<iid>.<sub>.test_output.txt).  Reuses the data assembly of hunksub_summary.py.
    python hunk_lenient_level.py  -> stdout (saved as results/hunk_lenient.txt)
"""
import json, re, glob, collections, hashlib
ES = "/proj/test_extender/ICLR/EditBoundaryDetection/exec_validation"
__file__ = ES + "/hunksub_summary.py"
exec(open(ES + "/hunksub_summary.py").read().split("def line(")[0])  # builds U (one row per substituted hunk) with h0/h1/judge
rows_all = [json.loads(l) for f in sorted(glob.glob(ES + "/results/hunksub_[0-7].jsonl")) for l in open(f) if l.strip()]
IFACE = [("format: syntax/indent", r"\b(SyntaxError|IndentationError)\b"),
         ("naming: missing name", r"\bNameError\b|cannot import name|\bImportError\b"),
         ("naming: attribute name", r"\bAttributeError\b"),
         ("interface: argument signature", r"unexpected keyword argument|positional argument|required positional"),
         ("logic: other TypeError", r"\bTypeError\b"),
         ("format: message wording", r"Regex pattern did not match|does not match|DID NOT WARN|not found in"),
         ("logic: did not raise", r"DID NOT RAISE|not raised"),
         ("logic: wrong value", r"\bAssertionError\b|\bassert\b|\bFAIL:"),
         ("logic: other exception", r"\b[A-Z]\w*(Error|Exception)\b")]
cause = {}
for s in rows_all:
    if not s["kind"].startswith("sub") or s.get("f2p_all_pass"): continue
    if not s.get("applied"): cause[(s["instance_id"], s["kind"])] = "format: patch did not apply"; continue
    try: out = open(f"{ES}/runlogs/hunksub/{s['instance_id']}.{s['kind']}.test_output.txt", errors="replace").read()
    except FileNotFoundError: continue
    seg = out.split("+ git checkout", 1)[-1]; k = "logic: no error found"
    for name, pat in IFACE:
        if re.search(pat, seg): k = name; break
    cause[(s["instance_id"], s["kind"])] = k
keyed = {}
for s in subs:
    a = abl.get((s["instance_id"], s.get("ablation")))
    if a is None or not gold.get(s["instance_id"], {}).get("f2p_all_pass"): continue
    keyed[(s["instance_id"], s["kind"])] = s
inf_keys = [k for k, s in keyed.items() if not abl[(s["instance_id"], s["ablation"])].get("f2p_all_pass")]
# rebuild per key from U order (U built in the same loop order as keyed)
uk = list(keyed)
assert len(uk) == len(U)
row = dict(zip(uk, U))
inf = [row[k] for k in inf_keys]
for k in inf_keys:
    u = row[k]; c = cause.get(k, "")
    u["iface"] = (not u["h1"]) and (c.startswith("format") or c.startswith("naming") or c.startswith("interface"))
    u["cause"] = c if not u["h1"] else "pass"
    u["L_judged"] = u["h1"] or (u["iface"] and u["judge"] in ("A", "B"))
    u["L_iface"] = u["h1"] or u["iface"]
def show(name, xs):
    n = len(xs); m = lambda k: sum(x[k] for x in xs) / n
    print(f"{name:<28} n={n:<4} H1 {m('h1'):.1%} | H1 or (format/naming failure AND judged A/B) {m('L_judged'):.1%} | H1 or format/naming failure {m('L_iface'):.1%} | H1 or judged A {m('h2'):.1%} | H1 or judged A/B {m('h2b'):.1%}")
show("all informative", inf); show("  without verbatim copies", [u for u in inf if not u["verbatim"]])
show("  sample 0", [u for u in inf if u["sample"] == 0]); show("  samples 1-5", [u for u in inf if u["sample"] != 0])
print(collections.Counter(u["cause"] for u in inf).most_common())
print("format/naming failures by judge label:", collections.Counter(u["judge"] for u in inf if u["iface"]))
iss = collections.defaultdict(list)
for k in inf_keys: iss[k[0]].append(row[k])
print(f"by issue ({len(iss)}): >=1 hunk OK under 'H1 or (format/naming AND judged A/B)':", f"{sum(any(u['L_judged'] for u in v) for v in iss.values())/len(iss):.1%}")
