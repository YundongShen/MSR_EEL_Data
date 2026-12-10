"""Run the hunk-substitution variants (hunksub_prepare.py) in the official SWE-bench images, one sandbox per issue.

Same machinery as run_eval.py (sandbox build, patch application, eval script, official grading); the repository is
reset before each variant.  An ablation whose patch is empty is the base commit, where FAIL_TO_PASS fails by definition
of SWE-bench, so it is recorded without a run.  Resumable: finished (issue, variant) pairs are skipped.
    python run_hunksub.py --ids <comma list> --out results/hunksub_<k>.jsonl --logdir runlogs/hunksub --scratch <dir>
"""
import argparse
import json
import shutil
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from run_eval import E, LOCK, build_sandbox, image_of, run_kind, make_test_spec

META = ("tier", "sample", "hunk_id", "filepath", "old_start_line", "verbatim_gold", "ablation", "removed")


def do_issue(task, inst, args, done, out_fh):
    iid = task["instance_id"]
    todo = [v for v in task["variants"] if (iid, v["kind"]) not in done]
    if not todo:
        return
    outdir = Path(args.logdir)
    sb = Path(args.scratch) / "sb" / iid
    rows = []

    def emit(row):
        with LOCK:
            out_fh.write(json.dumps(row) + "\n"); out_fh.flush()

    try:
        spec = make_test_spec(inst, namespace="swebench")
        image = image_of(spec, iid)
        need_box = any(v.get("patch") for v in todo)
        if need_box:
            with open(outdir / f"{iid}.build.log", "w") as blog:
                ok, build_s, err = build_sandbox(image, sb, blog)
            if not ok:
                for v in todo:
                    emit({"instance_id": iid, "kind": v["kind"], **{k: v[k] for k in META if k in v},
                          "error": "sandbox_build_failed: " + err})
                return
        for v in todo:
            base = {"instance_id": iid, **{k: v[k] for k in META if k in v}}
            if not v.get("patch"):
                r = {"kind": v["kind"], "applied": None, "resolved": False, "f2p_all_pass": False, "f2p_success": 0,
                     "note": "empty patch = base commit: FAIL_TO_PASS fails by definition"}
            else:
                r = run_kind(spec, iid, v["kind"], v["patch"], sb, outdir, args.timeout)
            emit({**base, **r})
            rows.append(r)
    except Exception:
        emit({"instance_id": iid, "kind": "issue_error", "error": traceback.format_exc()[-1500:]})
    finally:
        shutil.rmtree(sb, ignore_errors=True)
    n_sub = sum(1 for r in rows if r["kind"].startswith("sub_"))
    n_ok = sum(1 for r in rows if r["kind"].startswith("sub_") and r.get("f2p_all_pass"))
    print(time.strftime("%H:%M:%S"), iid, f"variants {len(rows)}, sub F2P pass {n_ok}/{n_sub}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(E / "tasks_hunksub.jsonl"))
    ap.add_argument("--hf", default=str(E / "swebench_test_hf.jsonl"))
    ap.add_argument("--ids", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--out", required=True)
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--scratch", required=True)
    args = ap.parse_args()
    hf = {json.loads(l)["instance_id"]: json.loads(l) for l in open(args.hf)}
    want = set(args.ids.split(","))
    tasks = [json.loads(l) for l in open(args.tasks)]
    tasks = [t for t in tasks if t["instance_id"] in want]
    done = set()
    if Path(args.out).exists():
        done = {(d["instance_id"], d["kind"]) for d in (json.loads(l) for l in open(args.out) if l.strip())
                if "error" not in d}  # sandbox/pull failures are retried on resume
    Path(args.logdir).mkdir(parents=True, exist_ok=True)
    print(f"{len(tasks)} issues, {sum(len(t['variants']) for t in tasks)} variants ({len(done)} done), "
          f"workers={args.workers}", flush=True)
    with open(args.out, "a") as out_fh, ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(lambda t: do_issue(t, hf[t["instance_id"]], args, done, out_fh), tasks))


if __name__ == "__main__":
    main()
