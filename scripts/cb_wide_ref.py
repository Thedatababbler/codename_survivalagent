#!/usr/bin/env python
"""The "wide limit" diagnostic after the test of e9 (user decision 2026-12-13; docs/CONTEXTBENCH.md section 34.5).

g05 and g08 branch on whether a run has a cost limit; with none they take a branch no generation was selected on.
Here they get a cost limit that is never reached: three times what pi_0 spent on the same instance with no limit
(the run of ``scripts/cb_free_ref.py``), with the pool of compactions and a number of handoffs that is never reached.
Everything else is the "enough budget" reference's: the same commit of the run directory, the same eight
needle_retention instances of the test set. It only starts ``scripts/cb_run.py``. Costs quota.

    python scripts/cb_wide_ref.py --root /root/projects/survival-test --tag e9wide --free-tag e9free
"""
from __future__ import annotations
import argparse, json, subprocess, sys, threading
from pathlib import Path

CAP = 18_000_000
GROUPS = {"g05": "configs/cb_skills_e9_g05", "g08": "configs/cb_skills_e9_g08"}
ITEMS = [("K6-C36", 4001, 1_100_000), ("K8-C48", 4001, 1_900_000)] + [("K8-C60", s, 2_500_000) for s in range(4001, 4007)]
NO_LIMIT_HANDOFFS = 1000
TIMES = 3


def pi0_cost(root: Path, free_tag: str, level: str, seed: int) -> float:
    d = root / "outputs" / "cb" / f"{free_tag}-pi0-{level}"
    for ln in (d / "runs.jsonl").read_text().splitlines():
        r = json.loads(ln)
        if r["seed"] == seed:
            res = json.loads((d / r["run"] / "result.json").read_text())
            if (res.get("config") or {}).get("cost_limit"):
                raise SystemExit(f"{d.name} seed {seed}: that run had a cost limit")
            return float(res["cost"]["total"])
    raise SystemExit(f"{d.name}: no run of seed {seed}")


def used(root: Path, tag: str, g: str) -> int:
    n = 0
    for d in (root / "outputs" / "cb").glob(f"{tag}-{g}-*"):
        got = set()
        f = d / "runs.jsonl"
        if f.is_file():
            for ln in f.read_text().splitlines():
                r = json.loads(ln); got.add(r["run"]); n += int(r.get("prompt_tokens") or 0)
        for led in d.glob("*/ledger.json"):
            if led.parent.name not in got:
                try:
                    n += sum(int(e.get("prompt_tokens") or 0) for e in json.loads(led.read_text()).get("events", []) if e.get("event") == "charge")
                except Exception:
                    pass
    return n


def group(root: Path, tag: str, free_tag: str, g: str, log: Path, out: dict, limits: dict) -> None:
    share = CAP // len(GROUPS)
    for lv, seed, cap in ITEMS:
        left = share - used(root, tag, g)
        if left < cap:
            out[g] = f"STOPPED before {lv} {seed}: {left} left of the group's {share}"
            return
        limit = limits[f"{lv}-{seed}"]
        cmd = [sys.executable, str(root / "scripts" / "cb_run.py"), "--round", f"{tag}-{g}-{lv}", "--arm", "evolved", "--tokens", str(cap),
               "--batch-tokens", str(cap), "--handoff", "--cost-limit", str(limit), "--max-handoffs", str(NO_LIMIT_HANDOFFS),
               "--skills", str(root / GROUPS[g]), "--skills-id", g, "--run", f"needle_retention:{lv}:{seed}"]
        with (log / f"{tag}-{g}-{lv}.log").open("a") as fh:
            fh.write("CMD " + " ".join(cmd) + "\n"); fh.flush()
            code = subprocess.call(cmd, cwd=str(root), stdout=fh, stderr=subprocess.STDOUT)
        print(f"RUN {g} {lv} {seed}: cost limit {limit}; exit code {code}; the group has used {used(root, tag, g)} of {share}", flush=True)
        if code:
            out[g] = f"STOPPED at {lv} {seed} (exit code {code}); see {log / f'{tag}-{g}-{lv}.log'}"
            return
    out[g] = "DONE"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--tag", default="e9wide"); ap.add_argument("--free-tag", default="e9free")
    a = ap.parse_args()
    root = Path(a.root)
    log = root / "outputs" / "cb_test" / a.tag; log.mkdir(parents=True, exist_ok=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(root), text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=str(root), text=True).strip())
    limits = {f"{lv}-{s}": round(TIMES * pi0_cost(root, a.free_tag, lv, s)) for lv, s, _ in ITEMS}
    (log / "commit.json").write_text(json.dumps({"commit": head, "dirty": dirty, "cost_limits": limits, "times_pi0_cost_without_a_limit": TIMES}))
    print(f"COMMIT {head} dirty={dirty}\nLIMITS {json.dumps(limits)}", flush=True)
    if dirty:
        return 1
    out: dict = {}
    ts = [threading.Thread(target=group, args=(root, a.tag, a.free_tag, g, log, out, limits)) for g in GROUPS]
    for t in ts: t.start()
    for t in ts: t.join()
    print(json.dumps(out), flush=True)
    return 0 if all(v == "DONE" for v in out.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
