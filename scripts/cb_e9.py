#!/usr/bin/env python3
"""Evolution e9 (docs/survival_local_handoff.md section 18; docs/CONTEXTBENCH.md section 33). SPENDS quota.

    python scripts/cb_e9.py --out outputs/cb_evo/e9 [--baseline-only] [--max-generations N] [--resume "<why>"]

e7's driver with e8's frontier as the first parent, several kinds of task and the check of every request to the
evolver (src/survival/cb_e9.py). Runs from a fixed commit. ``--resume``: an evolution that stopped is taken up
again where it stopped (an interrupted generation keeps its runs); the reason is recorded in its state.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import cb_e7 as DRIVER  # noqa: E402
from survival import cb_e9 as E9  # noqa: E402

PARENT = ROOT / "configs" / "cb_skills_e8_g02"         # e8's frontier (a copy of e8's combos/g02)
CONFIG = ROOT / "configs" / "cb_evolution_e9.json"
RESUME = [""]


def globbed(patterns: list[str], what: str) -> list[Path]:
    out = []
    for p in patterns:                                  # a pattern must match something: the check cannot run on material that is not there
        got = sorted(ROOT.glob(p)) if "*" in p else [ROOT / p]
        if not got or not all(x.exists() for x in got):
            raise SystemExit(f"nothing matches {p} ({what}): e9 runs where the records of e7 and e8 are")
        out += got
    return out


def extra(cfg: dict, out: Path) -> dict:
    if cfg.get("adopt"):
        raise SystemExit("e9 takes over no run made before it")
    return {"forbidden": globbed(cfg["evolver_may_not_read"], "what the evolver may not read"), "allowed": [ROOT / p for p in cfg["pi0_files"]],
            "own": globbed(cfg["evolver_may_read"], "e8's own work"), "earlier": ROOT / cfg["earlier_state"], "resume": RESUME[0]}


if __name__ == "__main__":
    if "--resume" in sys.argv:
        i = sys.argv.index("--resume")
        RESUME[0] = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    raise SystemExit(DRIVER.main(CONFIG, PARENT, E9, extra))
