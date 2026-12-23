#!/usr/bin/env python3
"""The restart of e11 (user decision 2026-12-23; docs/CONTEXTBENCH.md section 41.4). Spends nothing.

    python scripts/cb_e11_restart.py

For each line A-D (no line may be running): the state as it was is kept, every generation (its combination, its
generation directory, its runs under outputs/cb) is moved to outputs/aborted/e11-first-start/e11<line>/, C and
pi_0's baseline stay, and nothing used so far is counted under the line's cap (``src/survival/cb_e11.restart``).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from survival import cb_e11 as E11  # noqa: E402

EVO = ROOT / "outputs" / "cb_evo"
RUNS = ROOT / "outputs" / "cb"
DEST = ROOT / "outputs" / "aborted" / "e11-first-start"


def used(st: dict) -> int:
    ev = st.get("evolver") or {}
    runs = sum(int(r["prompt_tokens"]) for c in st["combos"].values() for rs in c["runs"].values() for r in rs if not r.get("adopted"))
    return runs + sum(int(x.get("tokens_counted", 0)) for x in st.get("lost", [])) + int(ev.get("input_tokens", 0)) + int(ev.get("output_tokens", 0)) \
        + int(st.get("archived_tokens", 0)) - int(st.get("reset_tokens", 0))


def main() -> int:
    for L in "ABCD":
        out = EVO / f"e11{L}"
        pf = out / "process.json"
        if pf.is_file():
            import os
            pid = json.loads(pf.read_text())["pid"]
            try:
                os.kill(pid, 0)
                raise SystemExit(f"line {L} is running (pid {pid})")
            except ProcessLookupError:
                pass
        st = json.loads((out / "state.json").read_text())
        dest = DEST / f"e11{L}"
        dest.mkdir(parents=True, exist_ok=False)
        (dest / "state_before.json").write_text(json.dumps(st, indent=1))
        before = used(st)
        gone = E11.restart(st, before)
        for sub in ("generations", "combos"):
            for d in sorted((out / sub).glob("g*")):
                (dest / sub).mkdir(parents=True, exist_ok=True)
                shutil.move(str(d), str(dest / sub / d.name))
        moved = 0
        for d in sorted(RUNS.glob(f"e11{L}-g*")):
            (dest / "cb").mkdir(parents=True, exist_ok=True)
            shutil.move(str(d), str(dest / "cb" / d.name))
            moved += 1
        st["reset_tokens"] = 0
        st["reset_tokens"] = used(st)
        st["restarts"][-1]["kept_run_tokens_not_counted"] = st["reset_tokens"]
        (out / "state.json").write_text(json.dumps(st, indent=1))
        (dest / "archived.json").write_text(json.dumps({"combinations": sorted(gone["combos"]), "run_tokens": gone["tokens"], "evolver": gone["evolver"],
                                                        "history": gone["history"], "used_before": before}, indent=1))
        (out / "ENDED").unlink(missing_ok=True)
        print(json.dumps({"line": L, "used_before": before, "generations_out": sorted(gone["combos"]), "round_dirs_moved": moved,
                          "kept": sorted(st["combos"]), "used_now": used(st)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
