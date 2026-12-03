#!/usr/bin/env python3
"""Evolution e6 (docs/survival_local_handoff.md sections 7.5 and 8). SPENDS quota: started only after the user's go.

    uv run python scripts/cb_e6.py --out outputs/cb_evo/e6 [--baseline-only] [--max-generations N]

Runs from a fixed commit in a working directory of its own; the code of that directory is not updated while it runs
(the commit is recorded in ``<out>/commit.json`` and checked at every start). The parent's baseline first; above the
stop value the evolution does not begin. Then generations until a stop condition. Taken up again with the same
command: runs that have results are kept.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from adamas_unit.model import load_env  # noqa: E402
from orchestra.sandbox import breach  # noqa: E402
from orchestra.sandbox.guard import require_sandbox  # noqa: E402
from survival import cb as CB  # noqa: E402
from survival import cb_e6 as E6  # noqa: E402
from survival import cb_policy as POLICY  # noqa: E402
from survival import cb_run as RUN  # noqa: E402
from survival import cb_trial as TRIAL  # noqa: E402
from survival import cost as COST  # noqa: E402
from survival.lh.backends import evolver_complete  # noqa: E402

PARENT = ROOT / "configs" / "cb_skills_e6_parent"
CONFIG = ROOT / "configs" / "cb_evolution_e6.json"
E5_STATE = Path("/root/projects/survival/outputs/cb_evo/e5/state.json")     # read-only: what became of e5's proposals


def commit_guard(out: Path) -> str:
    """The commit this directory is at, and that its tracked files are unchanged; the same commit as at the start."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if dirty:
        raise SystemExit("this working directory has changed tracked files: e6 runs from a fixed commit")
    f = out / "commit.json"
    if f.is_file() and json.loads(f.read_text())["commit"] != head:
        raise SystemExit(f"e6 was started at {json.loads(f.read_text())['commit'][:12]}; this directory is at {head[:12]}")
    out.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"commit": head, "directory": str(ROOT)}))
    return head


def round_results(round_id: str, since: int) -> list[dict]:
    f = RUN.OUT / round_id / "runs.jsonl"
    out = []
    for line in (f.read_text().splitlines()[since:] if f.is_file() else []):
        x = json.loads(line)
        r = json.loads((RUN.OUT / round_id / x["run"] / "result.json").read_text())
        r.update({"void": bool(x.get("void")), "warning": int(x.get("warning") or 0), "critical": int(x.get("critical") or 0)})
        r["flagged"] = bool(x.get("critical")) and not r["void"]
        out.append(r)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline-only", action="store_true")
    ap.add_argument("--max-generations", type=int, default=30)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    cfg = json.loads(CONFIG.read_text())
    head = commit_guard(out)
    load_env()
    os.environ["UNIT_MODEL"] = cfg["models"]["executor"]
    require_sandbox("ContextBench evolution e6")
    CB.ensure()
    s = {**E6.SETTINGS, **cfg["settings"]}
    E6.check_settings(s)
    for fam, lv, seeds in ((s["family"], s["level"], s["seeds"]), (s["family"], s["hard_level"], s["hard_seeds"]), (s["check_family"], s["check_level"], s["check_seeds"])):
        for seed in seeds:
            CB.instance(fam, lv, seed)
    prices = COST.load()
    hs = RUN.handoff_settings()
    sub = {k: v["model"] for k, v in (hs.get("subagent_models") or {}).items()}
    models = {**cfg["models"], "subagent": hs["subagent"]["model"], "subagent_models": sub}
    for m in [cfg["models"]["executor"], cfg["models"]["summary"], models["subagent"], *sub.values(), cfg["evolver"]["model"]]:
        prices.of(m)
    limits = {"max_folds": RUN.RunConfig(tokens=1).compressions, "max_handoffs": hs["max_handoffs"], "sub_max_steps": hs["sub_max_steps"],
              "sub_max_window": hs["sub_max_window"] or CB.usable(), "sub_max_budget": hs["sub_max_budget"] or "no further limit",
              "sub_budget_share": f"{hs['sub_budget_share']} of the tokens left under the run's cap", "result_max_tokens": hs["result_max_tokens"],
              "spawns_per_handoff": POLICY.SPAWNS_PER_HANDOFF, "summarize_calls": POLICY.SUMMARIZE_CALLS, "summary_share": POLICY.SUMMARY_SHARE,
              "decides_per_call": POLICY.DECIDES_PER_CALL}
    complete = evolver_complete(out / "evolver_ledger.jsonl", prices=prices, overrides=cfg["evolver"])
    rounds: list[str] = []

    def run_batch(cid: str, sdir: Path, family: str, level: str, seeds: list[int], cap: int) -> tuple[list[dict], str]:
        rid = f"{out.name}-{cid}"
        f = RUN.OUT / rid / "runs.jsonl"
        since = len(f.read_text().splitlines()) if f.is_file() else 0
        cmd = [sys.executable, str(ROOT / "scripts" / "cb_run.py"), "--round", rid, "--arm", "evolved", "--handoff", "--skills", str(sdir),
               "--skills-id", cid, "--tokens", str(cap), "--parallel", str(max(2, int(cfg["parallel"]))), "--min-cap", str(cap)]
        for seed in seeds:
            cmd += ["--run", f"{family}:{level}:{seed}"]
        p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        (out / "batches").mkdir(parents=True, exist_ok=True)
        with (out / "batches" / f"{rid}.log").open("a", encoding="utf-8") as fh:
            fh.write(p.stdout + "\n" + p.stderr + "\n")
        if rid not in rounds:
            rounds.append(rid)
        stopped = [ln for ln in p.stdout.splitlines() if ln.startswith("STOPPED: ")]
        why = stopped[-1][9:] if stopped else ("" if p.returncode == 0 else f"cb_run.py exit code {p.returncode}")
        return round_results(rid, since), why

    def trial(parent: str, sources: dict[str, str], changed: list[str]) -> list[str]:
        """Before a proposal is written: its functions on recorded calls of the parent's runs (no model, nothing spent)."""
        dirs = sorted(d for d in (RUN.OUT / f"{out.name}-{parent}").glob("r*") if (d / POLICY.SAMPLES).is_file())
        return TRIAL.run(sources, changed, TRIAL.load(dirs))

    evo = E6.E6(out, trial=trial, run_batch=run_batch, complete=complete, parent_skills=PARENT, prices=prices, models=models, limits=limits, settings=s,
                earlier=E6.e5_history(E5_STATE))
    print(json.dumps({"commit": head, "prices": prices.sha256[:16], "models": models, "evolver": cfg["evolver"]["model"]}), flush=True)
    base = evo.baseline({k: int(v) for k, v in cfg["earlier_largest_run"].items()})
    print(json.dumps({"baseline": base}), flush=True)
    res = {"stopped": base["stopped"]}
    if not base["stopped"] and not a.baseline_only:
        res = evo.run(a.max_generations)
        print(json.dumps(res, indent=1), flush=True)
    dirs = [d for rid in rounds for d in sorted((RUN.OUT / rid).glob("r*")) if (d / "result.json").is_file()]
    print(breach.report_section([breach.scan_run(d, run_id=f"cb-{d.parent.name}-{d.name}", write=False) for d in dirs]))
    import cb_evolve as OLD
    print(OLD.policy_section(dirs))
    if res.get("stopped"):
        print("STOPPED: " + str(res["stopped"]))
    return 1 if res.get("stopped") else 0


if __name__ == "__main__":
    raise SystemExit(main())
