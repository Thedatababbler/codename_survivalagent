#!/usr/bin/env python3
"""e12 (user decision 2026-12-26, docs/AGENTWORLD.md section 9): one extended variant per evolution task.

Each of the 15 evolution tasks has two variants in upstream's augmented suite (``v1.3_augmented``: ``_v1``, ``_v2``).
One is chosen per task with a fixed seed (``random.Random(1227).choice(["v1", "v2"])`` in task order) and copied with
its checker into ``sealed/agentworld_split/evo_variants`` (0700 root, git-ignored). A variant's task number is
100 + the main task's. Only the evolution tasks' variants are read or copied; the test tasks' stay where they are.

    .venv/bin/python scripts/aw_variants.py          # refuses to overwrite
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUG = ROOT / "sealed" / "agentworld" / "repo" / "data_v0.1_multi" / "v1.3_augmented"
SPLIT = ROOT / "sealed" / "agentworld_split"
OUT = SPLIT / "evo_variants"
SEED = 1227


def main() -> int:
    if OUT.exists():
        print(f"{OUT} exists: the choice is fixed; refusing to overwrite", file=sys.stderr)
        return 2
    m = json.loads((SPLIT / "manifest.json").read_text())
    rng = random.Random(SEED)
    OUT.mkdir(mode=0o700)
    chosen = {}
    for n in sorted(m["evo"]):
        v = rng.choice(["v1", "v2"])
        ys = sorted(AUG.glob(f"task_{n:02d}_*_{v}.yaml"))
        assert len(ys) == 1, (n, v, ys)
        y = ys[0]
        ck = AUG / (y.name[:-5] + "_success_criteria.py")
        assert ck.is_file(), ck
        for f in (y, ck):
            shutil.copyfile(f, OUT / f.name)
            os.chmod(OUT / f.name, 0o600)
        chosen[100 + n] = {"base": n, "variant": v, "yaml": y.name, "checker": ck.name,
                           "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (y, ck)}}
    shutil.copyfile(SPLIT / "evo" / "verifier_utils.py", OUT / "verifier_utils.py")
    (OUT / "variants.json").write_text(json.dumps({"seed": SEED, "rule": "random.Random(1227).choice(['v1','v2']) per evolution task in order; number = 100 + main",
                                                   "variants": chosen}, indent=1))
    print(json.dumps({n: (c["base"], c["variant"]) for n, c in chosen.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
