#!/usr/bin/env python3
"""Evolution e9 (docs/survival_local_handoff.md section 18; docs/CONTEXTBENCH.md section 33). SPENDS quota.

    python scripts/cb_e9.py --out outputs/cb_evo/e9 [--baseline-only] [--max-generations N] [--resume "<why>"] [--move-commit "<why>"]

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
E9.RUN_ROOT[:] = [DRIVER.RUN.OUT]                      # where a run's breach log is read (WARNINGs of denied attempts only are recorded)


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


# the batch driver and this loop (how a batch ends, not how a run goes); 2026-12-10: the trial run of a proposal and the
# interface description given to the evolver -- neither is executed by a run
MAY_DIFFER = ("scripts/cb_run.py", "src/survival/cb_e9.py", "src/survival/cb_trial.py", "src/survival/interface_doc.py")


def move_commit(out: Path, why: str) -> None:
    """An evolution that stopped is taken up at a later commit (user decision 2026-12-08: the rule on long replies
    changed in the drivers only). Allowed when nothing a run executes differs between the two commits but the
    files of ``MAY_DIFFER``; the earlier commit and the reason are kept in ``commit_moves.jsonl``."""
    import json
    import subprocess
    import time

    import cb_test_e6 as TEST

    f = out / "commit.json"
    rec = json.loads(f.read_text())
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if rec["commit"] == head:
        return
    skills = [str(p.relative_to(ROOT)) for p in (ROOT / "configs").glob("cb_skills_*")]
    diff = subprocess.run(["git", "diff", "--name-only", rec["commit"], head, "--", *TEST.RUN_CODE, *skills, "configs/cb_evolution_e9.json"], cwd=ROOT, capture_output=True, text=True)
    changed = [x for x in diff.stdout.split() if x not in TEST.NOT_RUN_CODE and x not in MAY_DIFFER]
    if diff.returncode != 0 or changed:
        raise SystemExit(f"between {rec['commit'][:12]} and {head[:12]} the code of a run differs ({', '.join(changed) or diff.stderr.strip()}): not taken up here")
    with (out / "commit_moves.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "from": rec["commit"], "to": head, "why": why}) + "\n")
    f.write_text(json.dumps({"commit": head, "directory": str(ROOT)}))


if __name__ == "__main__":
    if "--move-commit" in sys.argv:                     # --move-commit "<why>" (with --out)
        i = sys.argv.index("--move-commit")
        why = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        move_commit(Path(sys.argv[sys.argv.index("--out") + 1]).resolve(), why)
    if "--resume" in sys.argv:
        i = sys.argv.index("--resume")
        RESUME[0] = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    raise SystemExit(DRIVER.main(CONFIG, PARENT, E9, extra))
