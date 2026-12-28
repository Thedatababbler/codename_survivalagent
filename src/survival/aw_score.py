"""AgentWorld: the task checker, run on the sealed side only (user decision 2026-12-25; docs/AGENTWORLD.md section 5).

Two uses, one mechanism:

- the early-stop check the upstream runner makes every 3 rounds from round 5 (``check``): the trajectory so far is
  checked and only ``stop`` (True/False) goes back to the runner; the checker's message stays in the run's sealed
  record (``outputs/aw_sealed/<run>/checks.jsonl``, 0700 root);
- the final scoring after the run (``score``): success, the checker's message, and the reconstructed partial
  success (upstream ``scripts/score_psr.py`` ``checkpoint_score``, "checkpoint_fraction_v1", applied to the message of
  the task's own v1.3 checker).

Each check copies, into a fresh scratch directory under ``outputs/aw_scoring`` (never /tmp), the trajectory, the
task's checker, ``verifier_utils.py`` and (final only) ``score_psr.py``, and runs a small script there as the scoring
user inside the scoring sandbox (``orchestra.sandbox.policy.confine_scoring``): it reads only that copy and the
interpreter. The scratch directory is removed afterwards. The checker is chosen by the task number from the sealed
split (``sealed/agentworld_split``), never from a path written in the trajectory. Test tasks are read only when the
caller passes ``allow_test``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from orchestra.sandbox import policy as SB

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "sealed" / "agentworld_split"
PSR_SRC = ROOT / "sealed" / "agentworld" / "repo" / "scripts" / "score_psr.py"
SCRATCH = ROOT / "outputs" / "aw_scoring"
SEALED = ROOT / "outputs" / "aw_sealed"
PYTHON = ROOT / "runtime" / "agentworld" / "venv" / "bin" / "python"
TIMEOUT = 120

CHILD = r'''
import importlib.util, json, sys
sys.path.insert(0, ".")
import verifier_utils  # noqa: F401  (the checker imports it by name)
spec = importlib.util.spec_from_file_location("task_checker", "checker.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
job = json.load(open("job.json"))
traj = json.load(open("trajectory.json"))
passed, msg = mod.verify(traj)
out = {"success": bool(passed), "message": str(msg)}
if job.get("final"):
    try:
        import score_psr
        out["psr"] = score_psr.checkpoint_score(job["task_key"], str(msg), bool(passed))
    except Exception as e:
        out["psr"] = None
        out["psr_error"] = type(e).__name__ + ": " + str(e)[:200]
json.dump(out, open("result.json", "w"))
'''


class ScoreError(RuntimeError):
    pass


def manifest() -> dict[str, Any]:
    return json.loads((SPLIT / "manifest.json").read_text())


def task_files(n: int, *, allow_test: bool = False) -> tuple[Path, Path, Path, str]:
    """(task YAML, checker, verifier_utils.py, task key) of main task ``n`` from the sealed split; ``n`` > 100: the
    chosen variant of evolution task ``n`` - 100 (``scripts/aw_variants.py``)."""
    m = manifest()
    if n > 100 and n - 100 in m["test"]:               # e12 test (2026-12-28): the chosen variant of test task n - 100
        if not allow_test:
            raise ScoreError(f"task {n} is the variant of a test task: read only by a test run (allow_test)")
        d = SPLIT / "test"
        v = json.loads((SPLIT / "test_variants.json").read_text())["variants"][str(n)]
        y, ck = d / v["yaml"], d / v["checker"]
        if not y.is_file() or not ck.is_file():
            raise ScoreError(f"task {n}: the variant's files are missing from the sealed split")
        return y, ck, d / "verifier_utils.py", v["yaml"].split("__")[-1][:-5]
    if n > 100:                                        # e12 (2026-12-26): the variant of evolution task n - 100
        if n - 100 not in m["evo"]:
            raise ScoreError(f"task {n} is not the variant of an evolution task")
        d = SPLIT / "evo_variants"
        v = json.loads((d / "variants.json").read_text())["variants"][str(n)]
        y, ck = d / v["yaml"], d / v["checker"]
        if not y.is_file() or not ck.is_file():
            raise ScoreError(f"task {n}: the variant's files are missing from the sealed split")
        return y, ck, d / "verifier_utils.py", v["yaml"][:-5]
    part = "evo" if n in m["evo"] else "test" if n in m["test"] else None
    if part is None:
        raise ScoreError(f"task {n} is in neither part of the split")
    if part == "test" and not allow_test:
        raise ScoreError(f"task {n} is a test task: read only by a test run (allow_test)")
    d = SPLIT / part
    if part == "evo":
        ys = sorted(d.glob(f"task_{n:02d}_*.yaml"))
    else:   # the main YAML of a test task (the variants carry their origin in the name)
        ys = sorted(d.glob(f"v1.3_benchmark__tasks_*__task_{n:02d}_*.yaml"))
    checker = d / (f"task_{n:02d}_success_criteria.py" if part == "evo" else f"v1.3_benchmark__task_{n:02d}_success_criteria.py")
    if len(ys) != 1 or not checker.is_file():
        raise ScoreError(f"task {n}: expected one task file and its checker in the sealed split")
    key = ys[0].name.split("__")[-1][:-5]
    return ys[0], checker, d / "verifier_utils.py", key


def _sealed_dir(run: str) -> Path:
    SEALED.mkdir(parents=True, exist_ok=True)
    os.chmod(SEALED, 0o700)
    d = SEALED / run
    d.mkdir(exist_ok=True)
    os.chmod(d, 0o700)
    return d


def _run(trajectory: dict, n: int, *, final: bool, allow_test: bool) -> dict[str, Any]:
    _, checker, utils, key = task_files(n, allow_test=allow_test)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    os.chmod(SCRATCH, 0o711)
    work = SCRATCH / uuid.uuid4().hex[:12]
    work.mkdir(mode=0o700)
    try:
        shutil.copyfile(checker, work / "checker.py")
        shutil.copyfile(utils, work / "verifier_utils.py")
        if final:
            shutil.copyfile(PSR_SRC, work / "score_psr.py")
        (work / "child.py").write_text(CHILD, encoding="utf-8")
        (work / "job.json").write_text(json.dumps({"final": final, "task_key": key}))
        (work / "trajectory.json").write_text(json.dumps(trajectory))
        cmd = [str(PYTHON), "child.py"]
        full, env, private = SB.confine_scoring(cmd, {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}, cwd=work)
        if private is None:
            raise ScoreError("the scoring sandbox is not in force: the checker does not run")
        try:
            p = subprocess.run(full, cwd=work, env=env, capture_output=True, text=True, timeout=TIMEOUT)
        finally:
            shutil.rmtree(private, ignore_errors=True)
        res = work / "result.json"
        if p.returncode != 0 or not res.is_file():
            raise ScoreError(f"the checker failed (exit {p.returncode}): {p.stderr[-400:]}")
        out = json.loads(res.read_text())
        out["task_key"] = key
        return out
    finally:
        shutil.rmtree(work, ignore_errors=True)


def check(run: str, trajectory: dict, n: int, *, allow_test: bool = False) -> bool:
    """The early-stop check: True when the task is done. The message goes to the sealed record only."""
    t0 = time.time()
    try:
        out = _run(trajectory, n, final=False, allow_test=allow_test)
        stop, err = bool(out["success"]), None
    except (ScoreError, subprocess.TimeoutExpired, OSError, ValueError) as e:
        out, stop, err = {}, False, f"{type(e).__name__}: {e}"[:400]
    rounds = len(trajectory.get("rounds") or [])
    with (_sealed_dir(run) / "checks.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"round": rounds, "stop": stop, "message": out.get("message"), "error": err,
                             "seconds": round(time.time() - t0, 2)}) + "\n")
    return stop


def score(run: str, trajectory: dict, n: int, *, allow_test: bool = False) -> dict[str, Any]:
    """The final scoring of a finished run: success, partial success (None when the message cannot be parsed),
    the checker's message. Written to the sealed record too."""
    out = _run(trajectory, n, final=True, allow_test=allow_test)
    psr = out.get("psr")
    rec = {"success": bool(out["success"]), "message": out.get("message"), "task_key": out.get("task_key"),
           "psr": None if not isinstance(psr, dict) else float(psr["PSR"]), "psr_detail": psr,
           "psr_error": out.get("psr_error")}
    (_sealed_dir(run) / "final.json").write_text(json.dumps(rec, indent=1))
    return rec
