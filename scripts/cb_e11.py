#!/usr/bin/env python3
"""Evolution e11: one line per kind of task (docs/survival_local_handoff.md section 35; docs/CONTEXTBENCH.md section 41). SPENDS quota.

    python scripts/cb_e11.py --line A [--out outputs/cb_evo/e11A] [--max-generations N] [--resume "<why>"]

e10's driver (scripts/cb_e10.py) for one line (src/survival/cb_e11.py): the line's items from
configs/cb_evolution_e11.json, e10s's runs of pi_0 on the same instances taken over, the trial before writing with
branches marked. The four lines run as four processes; how many runs are made at a time across all of them is one
shared width (``outputs/cb_evo/e11_slots/width.json``), changed once an hour by the failed tries of the last hour
(user decision 2026-12-22; the rule of 2026-12-11). Runs from a fixed commit; taken up again with the same command.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import time
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import cb_e7 as DRIVER  # noqa: E402
from adamas_unit.model import load_env  # noqa: E402
from orchestra.sandbox import breach  # noqa: E402
from orchestra.sandbox.guard import require_sandbox  # noqa: E402
from survival import cb as CB  # noqa: E402
from survival import cb_e10 as E10  # noqa: E402
from survival import cb_e11 as E11  # noqa: E402
from survival import service as SERVICE  # noqa: E402
from survival import cb_policy as POLICY  # noqa: E402
from survival import cb_run as RUN  # noqa: E402
from survival import cb_trial as TRIAL  # noqa: E402
from survival import cost as COST  # noqa: E402
from survival.lh.backends import evolver_complete  # noqa: E402

PARENT = ROOT / "configs" / "cb_skills_pi0"
CONFIG = ROOT / "configs" / "cb_evolution_e11.json"
SLOTS = ROOT / "outputs" / "cb_evo" / "e11_slots"


def adapt(width: dict) -> None:
    """Once an hour over all of e11's runs: fewer than ``up_below`` failed tries and none given up -> one more run at
    a time (at most ``max``); more than ``down_above``, or a call given up -> two fewer (at least ``min``)."""
    SLOTS.mkdir(parents=True, exist_ok=True)
    with (SLOTS / "adapt.lock").open("w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        f = SLOTS / "width.json"
        st = json.loads(f.read_text()) if f.is_file() else {"width": int(width["start"]), "checked": time.time(), "log": []}
        now = time.time()
        if now - float(st["checked"]) >= 3600:
            rows = [r for p in RUN.OUT.glob("e11?-*/r*/" + SERVICE.FILE) for r in SERVICE.read(p.parent)["rows"] if float(r.get("time") or 0) > now - 3600]
            gave = [r for r in rows if r.get("gave_up")]
            kinds = [SERVICE.kind(r) for r in rows]
            w = int(st["width"])
            if len(rows) > int(width["down_above"]) or gave:
                to = max(int(width["min"]), w - 2)
            elif len(rows) < int(width["up_below"]):
                to = min(int(width["max"]), w + 1)
            else:
                to = w
            st["log"].append({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "failed_tries": len(rows), "of_them_429": kinds.count("429"),
                              "of_them_503": kinds.count("503"), "of_them_other": kinds.count("other"), "given_up": len(gave), "from": w, "to": to})
            st["width"], st["checked"] = to, now
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=1))
        os.replace(tmp, f)                                  # whole or not at all: a reader never sees a half-written file (2026-12-23)


def width_now() -> int:
    with (SLOTS / "adapt.lock").open("w") as lk:
        fcntl.flock(lk, fcntl.LOCK_SH)
        return int(json.loads((SLOTS / "width.json").read_text())["width"])


@contextlib.contextmanager
def slot(width: dict):
    """One of the shared places for a run; waits while all are taken."""
    while True:
        adapt(width)
        for i in range(width_now()):
            fh = (SLOTS / f"slot{i}.lock").open("w")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fh.close()
                continue
            try:
                yield i
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
                fh.close()
            return
        time.sleep(20)


def globbed(patterns: list[str], what: str) -> list[Path]:
    out = []
    for p in patterns:
        got = sorted(ROOT.glob(p)) if "*" in p else [ROOT / p]
        if not got or not all(x.exists() for x in got):
            raise SystemExit(f"nothing matches {p} ({what})")
        out += got
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", required=True, choices=list("ABCD"))
    ap.add_argument("--out", default="")
    ap.add_argument("--baseline-only", action="store_true")
    ap.add_argument("--max-generations", type=int, default=30)
    ap.add_argument("--resume", default="")
    ap.add_argument("--config", default=str(CONFIG), help="the evolution's config (default e11's)")
    ap.add_argument("--quota-wait", type=int, default=1800, help="seconds between probes while every account is at its usage limit")
    a = ap.parse_args()
    out = Path(a.out or f"outputs/cb_evo/e11{a.line}").resolve()
    cfg = json.loads(Path(a.config).read_text())
    if out.name != f"e11{a.line}":
        raise SystemExit("a line's directory is outputs/cb_evo/e11<line>")
    cfg["settings"] = {**cfg["settings"], "items": cfg["lines"][a.line]["items"]}
    head = DRIVER.commit_guard(out)
    load_env()
    os.environ["UNIT_MODEL"] = cfg["models"]["executor"]
    os.environ["SURVIVAL_EXECUTOR_MODEL"] = cfg["models"]["executor"]     # cb_run.py reads the .env again; this wins over it
    if cfg["models"]["summary"] != cfg["models"]["executor"]:
        raise SystemExit("cb_run.py runs the executor and the summaries on one model")
    if cfg["models"].get("subagent"):
        os.environ["SURVIVAL_SUBAGENT_MODEL"] = cfg["models"]["subagent"]
    require_sandbox("ContextBench evolution " + out.name)
    CB.ensure()
    E10.RUN_ROOT[:] = [RUN.OUT]
    s = {**E11.SETTINGS, **cfg["settings"], "kinds": [a.line]}
    E10.check_settings(s)
    for x in s["items"].values():
        for seed in x["seeds"]:
            CB.instance(x["family"], x["level"], seed)
    prices = COST.load()
    hs = RUN.handoff_settings()
    sub = {k: v["model"] for k, v in (hs.get("subagent_models") or {}).items()}
    models = {"executor": cfg["models"]["executor"], "summary": cfg["models"]["summary"], "subagent": hs["subagent"]["model"], "subagent_models": sub}
    for m in [cfg["models"]["executor"], cfg["models"]["summary"], models["subagent"], *sub.values(), cfg["evolver"]["model"]]:
        prices.of(m)
    limits = {"sub_max_steps": hs["sub_max_steps"], "sub_max_window": hs["sub_max_window"] or CB.usable(),
              "sub_max_budget": hs["sub_max_budget"] or "no further limit", "sub_budget_share": f"{hs['sub_budget_share']} of the tokens left under the run's cap",
              "result_max_tokens": hs["result_max_tokens"], "spawns_per_handoff": POLICY.SPAWNS_PER_HANDOFF, "summarize_calls": POLICY.SUMMARIZE_CALLS,
              "summary_share": POLICY.SUMMARY_SHARE, "decides_per_call": POLICY.DECIDES_PER_CALL, "compressions_pool": RUN.RunConfig(tokens=1).compressions}
    complete = evolver_complete(out / "evolver_ledger.jsonl", prices=prices, overrides=cfg["evolver"])
    if cfg["evolver"]["model"] == cfg["models"]["executor"]:     # e10s from 2026-12-19: the probe of the executor's model is the evolver's
        complete = E10.patient(complete, out / "pauses.jsonl", a.quota_wait, E10.probe_model)
    rounds: list[str] = []

    def one_run(cid: str, sdir: Path, family: str, plevel: str, seed: int, cap: int, batch_cap: int, limit: float) -> tuple[list[dict], str]:
        level = plevel.split("__")[0]
        rid = f"{out.name}-{cid}-{plevel}-s{seed}"
        f = RUN.OUT / rid / "runs.jsonl"
        since = len(f.read_text().splitlines()) if f.is_file() else 0
        cmd = [sys.executable, str(ROOT / "scripts" / "cb_run.py"), "--round", rid, "--arm", "evolved", "--handoff", "--skills", str(sdir),
               "--skills-id", cid, "--tokens", str(min(cap, batch_cap)), "--batch-tokens", str(batch_cap), "--cost-limit", str(limit),
               "--max-handoffs", str(int(s["max_handoffs"])), "--numeric-cost", "--branches", "--run", f"{family}:{level}:{seed}"]
        if s.get("max_folds"):
            cmd += ["--max-folds", str(int(s["max_folds"]))]
        while True:
            before = {d.name for d in (RUN.OUT / rid).glob("r*")}
            with slot(cfg["width"]):
                p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
            new = [d for d in (RUN.OUT / rid).glob("r*") if d.name not in before]
            if p.returncode == 0 or not E10.quota_exhausted(new):
                break
            (out / "batches").mkdir(parents=True, exist_ok=True)
            with (out / "batches" / f"{rid}.log").open("a", encoding="utf-8") as fh:
                fh.write(p.stdout + "\n" + p.stderr + "\n")
            E10.wait_for_quota(out / "pauses.jsonl", rid, [str(d) for d in new], a.quota_wait, E10.probe_model)
        (out / "batches").mkdir(parents=True, exist_ok=True)
        with (out / "batches" / f"{rid}.log").open("a", encoding="utf-8") as fh:
            fh.write(p.stdout + "\n" + p.stderr + "\n")
        if rid not in rounds:
            rounds.append(rid)
        stopped = [ln for ln in p.stdout.splitlines() if ln.startswith("STOPPED: ")]
        why = stopped[-1][9:] if stopped else ("" if p.returncode == 0 else f"cb_run.py exit code {p.returncode}")
        return DRIVER.round_results(rid, since), why

    def run_batch(cid: str, sdir: Path, family: str, plevel: str, seeds: list[int], cap: int, batch_cap: int, limits: dict[int, float]) -> tuple[list[dict], str]:
        """The seeds of one task side by side, each a round of its own (its cost limit is its own)."""
        each = max(1, batch_cap // max(1, len(seeds)))
        with ThreadPoolExecutor(max_workers=len(seeds)) as pool:
            got = list(pool.map(lambda sd: one_run(cid, sdir, family, plevel, sd, cap, each, limits[sd]), seeds))
        return [r for rs, _ in got for r in rs], next((w for _, w in got if w), "")

    def trial(parent: str, sources: dict[str, str], changed: list[str]) -> list[str]:
        dirs = sorted(d for rd in RUN.OUT.glob(f"{out.name}-{parent}-*") for d in rd.glob("r*") if (d / POLICY.SAMPLES).is_file())
        return TRIAL.run(sources, changed, TRIAL.load(dirs), branches=True)

    def lost_tokens(cid: str, plevel: str, seed: int, known: set) -> tuple[int, list[str]]:
        """The prompt tokens booked in the ledgers of this seed's run directories that have no result."""
        return E10.lost_run_tokens(RUN.OUT / f"{out.name}-{cid}-{plevel}-s{seed}", known)

    evo = E11.E11(out, kind=a.line, adopt_from=ROOT / cfg["adopt_from"], adopt_rounds=RUN.OUT, forbidden=globbed(cfg["evolver_may_not_read"], "what the evolver may not read"), allowed=[ROOT / p for p in cfg["pi0_files"]],
                  complete=complete, run_batch=run_batch, parent_skills=PARENT, prices=prices, models=models, limits=limits, settings=s,
                  trial=trial, resume=a.resume, lost_tokens=lost_tokens)
    (out / "process.json").write_text(json.dumps({"pid": os.getpid(), "log": str(out.parent / f"{out.name}.log"), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                                  "commit": head}, indent=1))
    print(json.dumps({"commit": head, "prices": prices.sha256[:16], "models": models, "evolver": cfg["evolver"]["model"], "line": a.line}), flush=True)
    base = evo.baseline()
    print("BASELINE " + json.dumps(base), flush=True)
    res = {"stopped": base["stopped"]}
    if not base["stopped"] and not a.baseline_only:
        res = evo.run(a.max_generations)
        print(json.dumps(res, indent=1), flush=True)
    dirs = [d for rid in rounds for d in sorted((RUN.OUT / rid).glob("r*")) if (d / "result.json").is_file()]
    print(breach.report_section([breach.scan_run(d, run_id=f"cb-{d.parent.name}-{d.name}", write=False) for d in dirs]))
    if res.get("stopped"):
        print("STOPPED: " + str(res["stopped"]))
    return 1 if res.get("stopped") else 0


if __name__ == "__main__":
    raise SystemExit(main())
