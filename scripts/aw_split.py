#!/usr/bin/env python3
"""Split AgentWorld's 45 three-agent main tasks into an evolution set (15) and a test set (30) -- user decision 2026-12-25.

Fixed seed, no model call. The 15 evolution tasks (task YAML + its checker + verifier_utils.py) are copied into
``sealed/agentworld_split/evo``; the 30 test tasks with every variant of them in the v1.3 suite (main YAML,
exp1_rerun / exp2_rerun copies, the augmented v1/v2 YAMLs, and all their checkers) into ``sealed/agentworld_split/test``.
Both are 0700 root and git-ignored. The test directory is never read by the driver unless a test run asks for it
explicitly; this script copies it by file name only and prints no content of it.

Also fixes, with a second seed, the 8 evolution tasks used for the baseline (``baseline_8``).

    .venv/bin/python scripts/aw_split.py            # writes sealed/agentworld_split/ (refuses to overwrite)
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "sealed" / "agentworld" / "repo"
MAIN = REPO / "data_v0.1_multi" / "v1.3_benchmark"
AUG = REPO / "data_v0.1_multi" / "v1.3_augmented"
OUT = ROOT / "sealed" / "agentworld_split"

SPLIT_SEED = 1225          # >= 1000 and not 42-49 (project rule)
BASELINE_SEED = 1226
N_EVO = 15
N_BASELINE = 8
EXCLUDED: dict[int, str] = {}   # none: see docs/AGENTWORLD.md section 5.1 (smelting / swimming)


def three_agent_tasks() -> dict[int, Path]:
    import yaml

    out: dict[int, Path] = {}
    for f in sorted((MAIN / "tasks_01_50").glob("task_*.yaml")) + sorted((MAIN / "tasks_51_100").glob("task_*.yaml")):
        n = int(re.match(r"task_(\d+)_", f.name).group(1))
        d = yaml.safe_load(f.read_text())
        if sum(1 for k in d if re.fullmatch(r"agent_\d+", k)) == 3:
            out[n] = f
    return out


def variants(n: int) -> list[Path]:
    """Every file of task n in the v1.3 suite: YAMLs and checkers, main and variants."""
    pre = f"task_{n:02d}_"
    files = [p for p in (MAIN / "tasks_01_50").glob(pre + "*")] + [p for p in (MAIN / "tasks_51_100").glob(pre + "*")]
    files += [MAIN / f"task_{n:02d}_success_criteria.py"]
    for d in (MAIN / "exp1_rerun", MAIN / "exp2_rerun", AUG):
        files += [p for p in d.glob(pre + "*")]
    return sorted({p for p in files if p.is_file()})


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    if os.geteuid() != 0:
        print("run as root (the sealed directory is root-only)", file=sys.stderr)
        return 2
    if OUT.exists():
        print(f"{OUT} exists: the split is fixed; refusing to overwrite", file=sys.stderr)
        return 2
    tasks = three_agent_tasks()
    ids = sorted(n for n in tasks if n not in EXCLUDED)
    assert len(tasks) == 45 and ids == list(range(1, 46)), (len(tasks), ids[:5])
    rng = random.Random(SPLIT_SEED)
    evo = sorted(rng.sample(ids, N_EVO))
    test = sorted(set(ids) - set(evo))
    baseline = sorted(random.Random(BASELINE_SEED).sample(evo, N_BASELINE))

    OUT.mkdir(mode=0o700)
    os.chmod(OUT, 0o700)
    manifest: dict = {"split_seed": SPLIT_SEED, "baseline_seed": BASELINE_SEED, "excluded": EXCLUDED,
                      "method": "random.Random(split_seed).sample(sorted ids 1..45, 15) -> evo; the rest -> test; "
                                "random.Random(baseline_seed).sample(sorted evo, 8) -> baseline_8",
                      "evo": evo, "test": test, "baseline_8": baseline, "files": {"evo": {}, "test": {}}}
    for part, group in (("evo", evo), ("test", test)):
        d = OUT / part
        d.mkdir(mode=0o700)
        shutil.copy2(MAIN / "verifier_utils.py", d / "verifier_utils.py")
        manifest["files"][part]["verifier_utils.py"] = sha(d / "verifier_utils.py")
        for n in group:
            src = [tasks[n], MAIN / f"task_{n:02d}_success_criteria.py"] if part == "evo" else variants(n)
            for i, p in enumerate(src):
                # several variants share a file name (exp1/exp2 copies of the main YAML): keep their origin in the name
                rel = p.relative_to(REPO / "data_v0.1_multi")
                name = p.name if part == "evo" else str(rel).replace("/", "__")
                shutil.copy2(p, d / name)
                manifest["files"][part][name] = sha(d / name)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    for p in OUT.rglob("*"):
        os.chmod(p, 0o700 if p.is_dir() else 0o600)
    print(json.dumps({"evo": evo, "baseline_8": baseline, "test_count": len(test),
                      "test_files": len(manifest["files"]["test"]), "evo_files": len(manifest["files"]["evo"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
