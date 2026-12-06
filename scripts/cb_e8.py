#!/usr/bin/env python3
"""Evolution e8 (docs/survival_local_handoff.md section 17; docs/CONTEXTBENCH.md section 31.17). SPENDS quota.

    python scripts/cb_e8.py --out outputs/cb_evo/e8 [--baseline-only] [--max-generations N]

e7's driver with pi_0 on the unified interface as the first parent and the check of every request to the evolver
(src/survival/cb_e8.py). Runs from a fixed commit, as e7.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import cb_e7 as DRIVER  # noqa: E402
from survival import cb_e8 as E8  # noqa: E402

PARENT = ROOT / "configs" / "cb_skills_pi0"            # pi_0 with the two empty functions (scripts/cb_build_unified.py)
CONFIG = ROOT / "configs" / "cb_evolution_e8.json"


def extra(cfg: dict, out: Path) -> dict:
    if cfg.get("adopt"):
        raise SystemExit("e8 takes over no run made before it")
    forbidden = []
    for p in cfg["evolver_may_not_read"]:               # a pattern must match something: the check cannot run on material that is not there
        got = sorted(ROOT.glob(p)) if "*" in p else [ROOT / p]
        if not got:
            raise SystemExit(f"nothing matches {p}: e8 runs where e7's record is")
        forbidden += got
    return {"forbidden": forbidden, "allowed": [ROOT / p for p in cfg["pi0_files"]]}


if __name__ == "__main__":
    raise SystemExit(DRIVER.main(CONFIG, PARENT, E8, extra))
