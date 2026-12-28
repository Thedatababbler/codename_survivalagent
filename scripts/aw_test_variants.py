#!/usr/bin/env python3
"""e12 test (user decision 2026-12-28, docs/AGENTWORLD.md section 9.6): one extended variant per test task.

The same rule as the evolution tasks' (``scripts/aw_variants.py``): ``random.Random(1227).choice(["v1", "v2"])`` for
each test task in order. The choice is made from the file names in ``sealed/agentworld_split/manifest.json`` only (no
task file is opened); the files already sit in the sealed ``test`` part. A variant's task number is 100 + the main
task's. Writes ``sealed/agentworld_split/test_variants.json`` (0600 root); refuses to overwrite.
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "sealed" / "agentworld_split"
OUT = SPLIT / "test_variants.json"
SEED = 1227


def choose(m: dict) -> dict:
    names = list(m["files"]["test"])
    rng = random.Random(SEED)
    out = {}
    for n in sorted(m["test"]):
        v = rng.choice(["v1", "v2"])
        ys = [x for x in names if x.startswith(f"v1.3_augmented__task_{n:02d}_") and x.endswith(f"_{v}.yaml")]
        assert len(ys) == 1, (n, v, ys)
        ck = ys[0][:-5] + "_success_criteria.py"
        assert ck in names, ck
        out[str(100 + n)] = {"base": n, "variant": v, "yaml": ys[0], "checker": ck}
    return out


def main() -> int:
    if OUT.exists():
        print(f"{OUT} exists: the choice is fixed; refusing to overwrite", file=sys.stderr)
        return 2
    m = json.loads((SPLIT / "manifest.json").read_text())
    ch = choose(m)
    OUT.write_text(json.dumps({"seed": SEED, "rule": "random.Random(1227).choice(['v1','v2']) per test task in order; number = 100 + main; chosen from manifest file names",
                               "variants": ch}, indent=1))
    os.chmod(OUT, 0o600)
    print(json.dumps({n: (c["base"], c["variant"]) for n, c in ch.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
