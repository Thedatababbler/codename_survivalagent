#!/usr/bin/env python3
"""Score a run of the local stack: the sealed-side stage. With a real judge model this SPENDS tokens.

    uv run python scripts/lh_judge.py --run <name> --arm fold_only --token-cap 3000000

Reads the sealed answers, asks the judge model once per answered question, and writes per-question verdicts
(``judged.json`` beside each session's result) and ``summary.json``: numbers only. Sessions already judged are not
judged again. The judge's model, prompt hash and sampling settings are recorded with the verdicts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from survival.lh import bcp as BCP  # noqa: E402
from survival.lh import judge as JUDGE  # noqa: E402
from survival.lh.backends import Client, Ledger  # noqa: E402

OUT = ROOT / "outputs" / "lh"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--token-cap", type=float, required=True)
    ap.add_argument("--sealed")
    ap.add_argument("--corpus")
    a = ap.parse_args()
    ds = BCP.Dataset(Path(a.sealed), Path(a.corpus)) if a.sealed and a.corpus else BCP.default()
    run_dir = OUT / a.run / a.arm
    client = Client(Ledger(run_dir / "judge_ledger.jsonl"))
    print(json.dumps(JUDGE.judge_run(run_dir, ds, client, token_cap=a.token_cap), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
