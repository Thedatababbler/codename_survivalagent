#!/usr/bin/env python3
"""Install the agent side of AgentWorld into ``runtime/agentworld/runner`` and keep our own lock of the runtime
(user decision 2026-12-25; docs/AGENTWORLD.md section 5).

The runner directory holds the upstream runner files copied from the sealed clone (upstream 23a07d5), with three
things removed on this side only, and our adapter:

- no checker: ``verification.py`` is our stub (the early-stop check is made on the sealed side), and no
  ``task_verifier.py`` / ``*_success_criteria.py`` / ``verifier_utils.py`` is copied;
- no master password: ``config.py``'s ``MASTER_PASSWORD`` and the two literal passwords of the benchmark endpoints in
  ``game_tools.py`` (endpoints the runner never calls) are replaced by an empty string. Login does not need it: the
  run's server has no database and takes the task's own password;
- ``aw_agent.py``, ``aw_runner.py`` from ``src/survival/aw_agentside``.

    .venv/bin/python scripts/aw_prepare_runner.py            # install (root), then write configs/agentworld_lock.json
    .venv/bin/python scripts/aw_prepare_runner.py --check    # verify the runtime against the lock (the driver does this)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from survival import aw_lock as LOCK  # noqa: E402

UPSTREAM = ROOT / "sealed" / "agentworld" / "repo" / "agents"
OURS = ROOT / "src" / "survival" / "aw_agentside"
RUNNER = ROOT / "runtime" / "agentworld" / "runner"
FILES = ["run.py", "base_agent.py", "openai_agent.py", "claude_agent.py", "qwen_agent.py", "deepseek_agent.py",
         "gemini_agent.py", "agent_factory.py", "game_tools.py", "tool_definitions.py", "console.py", "config.py",
         "config_loader.py", "experiment.py"]
PASSWORD = "agentworld-benchmark"
STRIP = {"config.py": [('MASTER_PASSWORD = "agentworld-benchmark"', 'MASTER_PASSWORD = ""  # survival: removed on the agent side')],
         "game_tools.py": [('"masterPassword": "agentworld-benchmark"', '"masterPassword": ""')]}


def install() -> dict:
    if os.geteuid() != 0:
        raise SystemExit("run as root")
    if RUNNER.exists():
        shutil.rmtree(RUNNER)
    RUNNER.mkdir(parents=True)
    rec = {"upstream": {}, "ours": {}, "stripped": {}}
    for n in FILES:
        src = (UPSTREAM / n).read_text(encoding="utf-8")
        rec["upstream"][n] = hashlib.sha256(src.encode()).hexdigest()
        for old, new in STRIP.get(n, []):
            k = src.count(old)
            if not k:
                raise SystemExit(f"{n}: {old!r} not found: the upstream file is not the one this script was written for")
            src = src.replace(old, new)
            rec["stripped"].setdefault(n, []).append({"what": old.split("=")[0].strip().strip('"'), "times": k})
        if PASSWORD in src:
            raise SystemExit(f"{n}: the master password is still in the agent-side copy")
        (RUNNER / n).write_text(src, encoding="utf-8")
    for n in ("aw_agent.py", "aw_runner.py", "verification.py"):
        shutil.copyfile(OURS / n, RUNNER / n)
        rec["ours"][n] = hashlib.sha256((OURS / n).read_bytes()).hexdigest()
    for p in [RUNNER, *RUNNER.iterdir()]:
        os.chown(p, 0, 0)
        os.chmod(p, 0o755 if p.is_dir() else 0o644)
    leaked = subprocess.run(["grep", "-rl", PASSWORD, str(RUNNER)], capture_output=True, text=True).stdout.strip()
    if leaked:
        raise SystemExit(f"the master password is in {leaked}")
    (RUNNER.parent / "runner_install.json").write_text(json.dumps(rec, indent=1))
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        bad = LOCK.check()
        print(json.dumps({"lock": "ok" if not bad else "MISMATCH", "differences": bad[:20]}, indent=1))
        return 1 if bad else 0
    rec = install()
    lock = LOCK.make()
    LOCK.PATH.write_text(json.dumps(lock, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"runner_files": len(FILES) + 3, "stripped": rec["stripped"], "lock": str(LOCK.PATH.relative_to(ROOT)),
                      "npm_packages": len(lock["npm"]), "python_packages": len(lock["python"])}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
