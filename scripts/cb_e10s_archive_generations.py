#!/usr/bin/env python3
"""Take the generations out of an e10-style evolution and keep only C and the parent's baseline (c0, p0). Spends nothing.

    python scripts/cb_e10s_archive_generations.py --out outputs/cb_evo/e10s --to outputs/aborted/e10s-gpt-evolver --why "<why>"

Used once, for e10s on 2026-12-19 (docs/CONTEXTBENCH.md section 39.2): the user had the evolver changed from
gpt-6.2-sol to claude-sonnet-5-5, and the generations start again from pi_0 on the same C and baseline. Moved to
``--to``: the run directories of the other combinations, their skill copies, batch logs and generation records, and
the evolver's ledger; a copy of the state before. The tokens of the moved runs keep counting against the cap
(``archived_tokens``). Refuses while any run or driver is active.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from survival import cb_e10 as E10  # noqa: E402
from survival import cb_run as RUN  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--to", required=True)
    ap.add_argument("--why", required=True)
    a = ap.parse_args()
    out, to = Path(a.out).resolve(), Path(a.to).resolve()
    if subprocess.run(["pgrep", "-f", "scripts/cb_(e10|run).py"], capture_output=True).returncode == 0:
        raise SystemExit("a driver or a run is active")
    if to.exists():
        raise SystemExit(f"{to} exists")
    state = json.loads((out / "state.json").read_text())
    (to / "cb").mkdir(parents=True)
    shutil.copy2(out / "state.json", to / "state_before.json")
    gone = E10.archive_generations(state)
    moved: list[str] = []
    for cid in gone["combos"]:
        for d in sorted(RUN.OUT.glob(f"{out.name}-{cid}-*")):
            shutil.move(str(d), str(to / "cb" / d.name))
            moved.append(d.name)
        for sub in ("combos", "generations"):
            if (out / sub / cid).exists():
                (to / sub).mkdir(exist_ok=True)
                shutil.move(str(out / sub / cid), str(to / sub / cid))
        for b in sorted((out / "batches").glob(f"{out.name}-{cid}-*")):
            (to / "batches").mkdir(exist_ok=True)
            shutil.move(str(b), str(to / "batches" / b.name))
    if (out / "evolver_ledger.jsonl").exists():
        shutil.move(str(out / "evolver_ledger.jsonl"), str(to / "evolver_ledger.jsonl"))
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "why": a.why, "combinations": sorted(gone["combos"]),
           "tokens_still_counted": gone["tokens"], "evolver_before": gone["evolver"], "frontier_before": gone["frontier"],
           "generation_before": gone["generation"], "run_directories_moved": len(moved), "to": str(to)}
    state.setdefault("archived", []).append(rec)
    (out / "state.json").write_text(json.dumps(state, indent=1, ensure_ascii=False))
    (to / "archived.json").write_text(json.dumps({**rec, "history_before": gone["history"]}, indent=1, ensure_ascii=False))
    print(json.dumps(rec, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
