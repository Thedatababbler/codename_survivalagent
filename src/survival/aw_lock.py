"""Our own lock of the AgentWorld runtime (user decision 2026-12-25): upstream commits no lockfile, so the versions
installed on 2026-12-24 are written down here and every batch checks the runtime against them before it starts.

``configs/agentworld_lock.json``: Node (version, sha256 of the binary), every npm package under the app's
``node_modules`` (path -> version), the Python packages of the runtime's venv, the server bundle's sha256, and the
sha256 of every file of the agent-side runner.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "runtime" / "agentworld"
PATH = ROOT / "configs" / "agentworld_lock.json"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _npm(app: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for pj in sorted((app / "node_modules").rglob("package.json")):
        rel = pj.parent.relative_to(app)
        parts = rel.parts
        # a package directory: node_modules/<name> or node_modules/@scope/<name>, at any depth
        if len(parts) < 2 or not (parts[-2] == "node_modules" or (len(parts) >= 3 and parts[-3] == "node_modules" and parts[-2].startswith("@"))):
            continue
        try:
            d = json.loads(pj.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(d, dict) and d.get("name") and d.get("version"):
            out[str(rel)] = str(d["version"])
    return out


def _python() -> dict[str, str]:
    code = ("import json, importlib.metadata as m; "
            "print(json.dumps({d.metadata['Name'].lower(): d.version for d in m.distributions()}))")   # the venv has no pip
    r = subprocess.run([str(RT / "venv" / "bin" / "python"), "-I", "-c", code], capture_output=True, text=True, check=True)
    return dict(sorted(json.loads(r.stdout).items()))


def make() -> dict[str, Any]:
    node = RT / "node" / "bin" / "node"
    ver = subprocess.run([str(node), "--version"], capture_output=True, text=True, check=True).stdout.strip()
    runner = RT / "runner"
    return {"node": {"version": ver, "sha256": _sha(node)},
            "npm": _npm(RT / "app"),
            "python": _python(),
            "server_bundle_sha256": _sha(RT / "app" / "packages" / "server" / "dist" / "main.cjs"),
            "runner": {p.name: _sha(p) for p in sorted(runner.iterdir()) if p.is_file() and p.suffix == ".py"},
            "upstream_commit": "23a07d5"}


def check() -> list[str]:
    """The differences between the runtime and the lock (empty: they match)."""
    if not PATH.exists():
        return ["no lock file"]
    want = json.loads(PATH.read_text())
    have = make()
    bad: list[str] = []
    for k in ("node", "server_bundle_sha256", "upstream_commit"):
        if want.get(k) != have.get(k):
            bad.append(k)
    for k in ("npm", "python", "runner"):
        w, h = want.get(k) or {}, have.get(k) or {}
        for n in sorted(set(w) | set(h)):
            if w.get(n) != h.get(n):
                bad.append(f"{k}:{n}: lock {w.get(n)} / installed {h.get(n)}")
    return bad
