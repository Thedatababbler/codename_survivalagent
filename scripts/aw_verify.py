#!/usr/bin/env python3
"""AgentWorld: the hand-made probe "pi_0 + verify before complete" (user decision 2026-12-26; docs/AGENTWORLD.md §8).

Group ``pi0_verify``: as "pi_0 broadcast" in every respect, except that each agent's first ``complete`` is answered
with its own inventory (from its own observation) and the task's objective text, and only its next ``complete`` ends
it (once per agent). The same 8 baseline tasks x 3 repetitions, cost limit 1e9, executor claude-sonnet-5-5; the
comparison is the 24 "pi_0 broadcast" runs of the baseline (not rerun). Every call's full input is saved
(``inputs.jsonl.gz`` in the run's record).

Allowance: 3e7 tokens (the service's counts). The baseline driver's loop is reused (alternation, lost runs run again,
stops only for a CRITICAL breach, the allowance, or three runs in a row lost). No smoke run.

    nohup .venv/bin/python scripts/aw_verify.py --out outputs/aw_verify --parallel 6 > outputs/aw_verify.log 2>&1 &
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import aw_baseline as B  # noqa: E402

B.ALLOWANCE = 30_000_000


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--parallel", type=int, default=6)
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    b = B.Batch(out, a.parallel)
    bad = B.LOCK.check()
    if bad:
        b.log(f"the runtime does not match the lock: {bad[:3]}")
        return 2
    b.state["pid"], b.state["log"] = os.getpid(), str(out.parent / (out.name + ".log"))
    b.state["stopped"] = None
    b.save()
    b.baseline(phase="verify", groups=("pi0_verify",))
    b.log(f"END stopped={b.state.get('stopped')} finished={b.state.get('finished')} used={b.state['used']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
