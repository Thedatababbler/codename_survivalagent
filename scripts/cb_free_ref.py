#!/usr/bin/env python
"""The "enough budget" reference after the test of e9 (user decision 2026-12-11; docs/CONTEXTBENCH.md section 34.4).

Three groups (pi0, g05, g08) on ten instances of the test set, with no cost limit, the pool of compactions and a
number of handoffs that is never reached; everything else is the test's: the same commit of the run directory, the
same instances, the same flags. It only starts ``scripts/cb_run.py`` (no run code of its own). One group is one
thread; a group's batches are made one after the other; every group has a third of the cap. A batch that stops
ends its group. Costs quota: say the expected use first.

    python scripts/cb_free_ref.py --root /root/projects/survival-test --tag e9free
"""
from __future__ import annotations
import argparse, json, subprocess, sys, threading
from pathlib import Path

CAP = 45_000_000                 # prompt tokens, all groups together (user decision)
GROUPS = {"pi0": "configs/cb_skills_pi0", "g05": "configs/cb_skills_e9_g05", "g08": "configs/cb_skills_e9_g08"}
# level: (family, seeds, cap of one run = 1.5 x the largest use measured with no cost limit, where it comes from)
LEVELS = [
    ("K6-C36", "needle_retention", [4001], 1_100_000),      # g01 without a limit: cost 154,999, about 4.8 prompt tokens per unit of cost
    ("K8-C48", "needle_retention", [4001], 1_900_000),      # g01 without a limit: cost 268,793
    ("t100", "sudoku_sketchpad", [4001, 4002], 3_200_000),  # pi0 without a limit: 2,133,783 (e6r-pi0)
    ("K8-C60", "needle_retention", [4001, 4002, 4003, 4004, 4005, 4006], 2_500_000),   # pi0 without a limit: at most 1,666,700 (e6-pi0)
]
NO_LIMIT_HANDOFFS = 1000         # "--max-handoffs 0" would mean the 8 of configs/contextbench.yaml


def used(root: Path, tag: str, g: str) -> int:
    n = 0
    for lv, *_ in LEVELS:
        d = root / "outputs" / "cb" / f"{tag}-{g}-{lv}"
        f = d / "runs.jsonl"
        got = set()
        if f.is_file():
            for ln in f.read_text().splitlines():
                r = json.loads(ln); got.add(r["run"]); n += int(r.get("prompt_tokens") or 0)
        for led in d.glob("*/ledger.json"):                  # runs without a result: by their own ledger
            if led.parent.name not in got:
                try:
                    n += sum(int(e.get("prompt_tokens") or 0) for e in json.loads(led.read_text()).get("events", []) if e.get("event") == "charge")
                except Exception:
                    pass
    return n


def group(root: Path, tag: str, g: str, log: Path, out: dict) -> None:
    share = CAP // len(GROUPS)
    for lv, fam, seeds, cap in LEVELS:
        left = share - used(root, tag, g)
        if left < cap:
            out[g] = f"STOPPED before {lv}: {left} left of the group's {share}"
            return
        batch = min(left, cap * len(seeds))
        cmd = [sys.executable, str(root / "scripts" / "cb_run.py"), "--round", f"{tag}-{g}-{lv}", "--arm", "evolved", "--tokens", str(cap),
               "--batch-tokens", str(batch), "--parallel", "2", "--lost-goes-on", "--min-cap", str(min(cap, batch // len(seeds))),
               "--handoff", "--max-handoffs", str(NO_LIMIT_HANDOFFS), "--skills", str(root / GROUPS[g]), "--skills-id", g]
        for s in seeds:
            cmd += ["--run", f"{fam}:{lv}:{s}"]
        with (log / f"{tag}-{g}-{lv}.log").open("a") as fh:
            fh.write("CMD " + " ".join(cmd) + "\n"); fh.flush()
            code = subprocess.call(cmd, cwd=str(root), stdout=fh, stderr=subprocess.STDOUT)
        print(f"BATCH {g} {lv}: exit code {code}; the group has used {used(root, tag, g)} of {share}", flush=True)
        if code:
            out[g] = f"STOPPED at {lv} (exit code {code}); see {log / f'{tag}-{g}-{lv}.log'}"
            return
    out[g] = "DONE"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--tag", default="e9free")
    a = ap.parse_args()
    root = Path(a.root)
    log = root / "outputs" / "cb_test" / a.tag; log.mkdir(parents=True, exist_ok=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(root), text=True).strip()
    (log / "commit.json").write_text(json.dumps({"commit": head, "dirty": bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=str(root), text=True).strip())}))
    print(f"COMMIT {head}", flush=True)
    out: dict = {}
    ts = [threading.Thread(target=group, args=(root, a.tag, g, log, out)) for g in GROUPS]
    for t in ts: t.start()
    for t in ts: t.join()
    print(json.dumps(out), flush=True)
    return 0 if all(v == "DONE" for v in out.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
