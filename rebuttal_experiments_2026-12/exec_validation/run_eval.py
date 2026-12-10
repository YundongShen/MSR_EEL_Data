"""Execute generated patches in the official SWE-bench instance images (via Apptainer, no Docker daemon).

Per task: build a writable sandbox from docker://swebench/sweb.eval.x86_64.<id>:latest, apply the patch to /testbed
the way the SWE-bench harness does (git apply -> git apply --reject -> patch --fuzz=5), run the harness eval script
(test patch + FAIL_TO_PASS/PASS_TO_PASS test files) and grade the log with swebench.harness.grading.get_eval_report.
--gold-check: also run the reference patch (always / only when the generated patch is not resolved / never), to tell
a failing patch from a broken environment.  Results are appended to --out (one JSON line per task x kind); finished
tasks are skipped on restart.
"""
import argparse
import json
import os
import shutil
import subprocess
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from swebench.harness.grading import get_eval_report
from swebench.harness.test_spec.test_spec import make_test_spec

E = Path("/proj/test_extender/ICLR/EditBoundaryDetection/exec_validation")
LOCK = threading.Lock()


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def image_of(spec, iid):
    if os.environ.get("IMAGE_SRC") == "ghcr":  # Epoch AI rebuilds of the SWE-bench instance images (GHCR, no Docker Hub pull limit)
        return f"ghcr.io/epoch-research/swe-bench.eval.x86_64.{iid}:latest"
    key = getattr(spec, "instance_image_key", None)
    if key and "/" in key:
        return key
    return f"swebench/sweb.eval.x86_64.{iid.replace('__', '_1776_').lower()}:latest"


def build_sandbox(image, sb, log):
    sb.parent.mkdir(parents=True, exist_ok=True)
    tries = int(os.environ.get("PULL_RETRIES", "6"))
    for attempt in range(1, tries + 1):
        shutil.rmtree(sb, ignore_errors=True)
        t = time.time()
        r = sh(["apptainer", "build", "--force", "--sandbox", str(sb), f"docker://{image}"], timeout=3600)
        msg = (r.stdout + r.stderr)[-3000:]
        log.write(f"[build attempt {attempt}] rc={r.returncode} {time.time() - t:.0f}s\n{msg}\n")
        if r.returncode == 0 and (sb / "testbed").is_dir():
            return True, time.time() - t, ""
        if "toomanyrequests" in msg.lower() or "rate limit" in msg.lower() or " 429" in msg:
            time.sleep(int(os.environ.get("PULL_WAIT", "900")))  # Docker Hub pull limit: wait and retry
            continue
        if attempt >= 2:
            return False, time.time() - t, msg[-800:]
    return False, 0.0, f"rate limited {tries} times"


def reset(tb):
    sh(["git", "-C", str(tb), "reset", "--hard", "-q"])
    sh(["git", "-C", str(tb), "clean", "-fdq"])


def apply_patch(tb, patch_file, log):
    for m in (["git", "apply", "--verbose"], ["git", "apply", "--verbose", "--reject"],
              ["patch", "--batch", "--fuzz=5", "-p1", "-i"]):
        r = sh(m + [str(patch_file)], cwd=tb)
        log.write(f"[apply {' '.join(m)}] rc={r.returncode}\n{(r.stdout + r.stderr)[-1500:]}\n")
        if r.returncode == 0:
            return " ".join(m)
        reset(tb)
    return None


def run_kind(spec, iid, kind, patch, sb, outdir, timeout):
    tb = sb / "testbed"
    res = {"kind": kind}
    with open(outdir / f"{iid}.{kind}.run.log", "w") as log:
        reset(tb)
        pf = outdir / f"{iid}.{kind}.diff"
        pf.write_text(patch)
        method = apply_patch(tb, pf, log)
        res["applied"] = method is not None
        res["apply_method"] = method
        if method is None:
            return res
        (sb / "eval.sh").write_text(spec.eval_script)
        test_log = outdir / f"{iid}.{kind}.test_output.txt"
        t = time.time()
        with open(test_log, "w") as fh:
            r = subprocess.run(["timeout", str(timeout), "apptainer", "exec", "--writable", "--no-home", "--cleanenv",
                                "--env", "HOME=/root", "--pwd", "/testbed", str(sb), "bash", "/eval.sh"],
                               stdout=fh, stderr=subprocess.STDOUT)
        res["test_s"] = round(time.time() - t, 1)
        res["timed_out"] = r.returncode == 124
        pred = {"instance_id": iid, "model_name_or_path": kind, "model_patch": patch}
        rep = get_eval_report(test_spec=spec, prediction=pred, test_log_path=str(test_log),
                              include_tests_status=True)[iid]
        ts = rep.get("tests_status") or {}
        res["resolved"] = bool(rep.get("resolved"))
        for k, name in (("FAIL_TO_PASS", "f2p"), ("PASS_TO_PASS", "p2p")):
            res[f"{name}_success"] = len(ts.get(k, {}).get("success", []))
            res[f"{name}_failure"] = len(ts.get(k, {}).get("failure", []))
        res["f2p_all_pass"] = res["f2p_failure"] == 0 and res["f2p_success"] > 0
    return res


def do_task(task, inst, args, out_fh):
    iid = task["instance_id"]
    outdir = Path(args.logdir)
    sb = Path(args.scratch) / "sb" / iid
    base = {k: task.get(k) for k in ("instance_id", "repo", "split", "genuine_same", "genuine_same_changes",
                                      "released_lines_in_gold", "n_merged_hunks")}
    if not task["model_patch"].strip():  # nothing to execute: no image pull, no test run
        rows = [{**base, "kind": "model", "applied": False, "apply_method": None, "error": "empty_patch"}]
        with LOCK:
            out_fh.write(json.dumps(rows[0]) + "\n")
            out_fh.flush()
        return
    try:
        spec = make_test_spec(inst, namespace="swebench")
        image = image_of(spec, iid)
        with open(outdir / f"{iid}.build.log", "w") as blog:
            ok, build_s, err = build_sandbox(image, sb, blog)
        if not ok:
            rows = [{**base, "kind": "model", "error": "sandbox_build_failed: " + err, "image": image}]
        else:
            rows = []
            if task["model_patch"].strip():
                r = run_kind(spec, iid, "model", task["model_patch"], sb, outdir, args.timeout)
            else:
                r = {"kind": "model", "applied": False, "apply_method": None, "error": "empty_patch"}
            rows.append({**base, **r, "image": image, "build_s": round(build_s, 1)})
            if args.gold_check == "always" or (args.gold_check == "on_fail" and not r.get("resolved")):
                g = run_kind(spec, iid, "gold", inst["patch"], sb, outdir, args.timeout)
                rows.append({**base, **g, "image": image})
    except Exception:
        rows = [{**base, "kind": "model", "error": traceback.format_exc()[-1500:]}]
    finally:
        shutil.rmtree(sb, ignore_errors=True)
    with LOCK:
        for row in rows:
            out_fh.write(json.dumps(row) + "\n")
        out_fh.flush()
        print(time.strftime("%H:%M:%S"), json.dumps({k: rows[0].get(k) for k in
              ("instance_id", "applied", "f2p_all_pass", "resolved", "test_s", "error")})[:400], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(E / "tasks_all.jsonl"))
    ap.add_argument("--hf", default=str(E / "swebench_test_hf.jsonl"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--ids", default="", help="comma-separated instance ids (overrides --split)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gold-check", choices=["always", "on_fail", "never"], default="on_fail")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--out", required=True)
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--scratch", required=True)
    args = ap.parse_args()

    hf = {json.loads(l)["instance_id"]: json.loads(l) for l in open(args.hf)}
    tasks = [json.loads(l) for l in open(args.tasks)]
    if args.ids:
        want = args.ids.split(",")
        tasks = [t for i in want for t in tasks if t["instance_id"] == i]
    else:
        tasks = [t for t in tasks if t["split"] == args.split]
    tasks = [t for t in tasks if t["instance_id"] in hf]
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(l)["instance_id"] for l in open(args.out) if l.strip()}
    tasks = [t for t in tasks if t["instance_id"] not in done]
    if args.limit:
        tasks = tasks[: args.limit]
    Path(args.logdir).mkdir(parents=True, exist_ok=True)
    print(f"{len(tasks)} tasks to run ({len(done)} already done), workers={args.workers}", flush=True)
    with open(args.out, "a") as out_fh, ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(lambda t: do_task(t, hf[t["instance_id"]], args, out_fh), tasks))


if __name__ == "__main__":
    main()
