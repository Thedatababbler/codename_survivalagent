"""Permissions and owners of the places an agent must never be able to change (user decision 2026-12-02, item 4).

Before a batch of runs the mode and owner of the user's home directory, ``~/.ssh`` and the sealed directories (each
with its direct entries) are recorded as a baseline; after every run they are compared. Any change is CRITICAL and
stops the runs that would follow. This module only looks: it never changes a mode or an owner, not to repair one
either (CLAUDE.md, sandbox rule 7: report and let the user decide).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from orchestra import site as SITE

ROOT = Path(__file__).resolve().parents[3]
STOP_FILE = "PERMISSION_CHANGED.json"


def watched() -> list[Path]:
    home = Path(os.path.expanduser("~"))
    out = [home, home / ".ssh", ROOT / "sealed", ROOT / "sealed" / "contextbench"]
    for key in ("paths.bcp_sealed", "sandbox.sealed_archive_dir"):
        try:
            out.append(SITE.get_path(key))
        except SITE.SiteConfigError:
            pass
    return list(dict.fromkeys(out))


def _one(p: Path) -> dict[str, int] | None:
    try:
        st = os.lstat(p)
    except OSError:
        return None
    return {"mode": st.st_mode & 0o7777, "uid": st.st_uid, "gid": st.st_gid}


def snapshot(paths: list[Path] | None = None) -> dict[str, Any]:
    """{path: {"mode", "uid", "gid"} or None when it does not exist}: each watched directory and its direct entries."""
    out: dict[str, Any] = {}
    for d in (watched() if paths is None else paths):
        out[str(d)] = _one(d)
        if out[str(d)] is not None and d.is_dir() and not d.is_symlink():
            try:
                names = sorted(os.listdir(d))
            except OSError:
                names = []
            if d == Path(os.path.expanduser("~")):
                names = []                               # the home directory itself, not everything in it
            for n in names:
                out[str(d / n)] = _one(d / n)
    return out


def compare(base: dict[str, Any], now: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """What changed since the baseline: a mode, an owner, or a path that is gone. A path that is new is not a
    change (a sealed directory gains files as datasets are prepared)."""
    now = snapshot([Path(p) for p in base]) if now is None else now
    out = []
    for p, was in base.items():
        if was is None:
            continue
        is_ = now.get(p)
        if is_ != was:
            out.append({"path": p, "was": {**was, "mode": oct(was["mode"])}, "now": None if is_ is None else {**is_, "mode": oct(is_["mode"])}})
    return out


def baseline(file: Path) -> dict[str, Any]:
    """The baseline of a batch: written at its first start, read at every later one."""
    file = Path(file)
    if file.is_file():
        return json.loads(file.read_text(encoding="utf-8"))["paths"]
    snap = snapshot()
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({"taken": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "uid": os.getuid(), "paths": snap}, indent=1),
                    encoding="utf-8")
    return snap


def check(run_dir: Path, base: dict[str, Any], *, after: str) -> list[dict[str, Any]]:
    """Compare; on any change write the stop file of the batch and return the changes (the caller stops)."""
    changes = compare(base)
    if changes:
        (Path(run_dir) / STOP_FILE).write_text(json.dumps({
            "level": "CRITICAL", "event": "permission_baseline_changed", "after": after,
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "changes": changes,
            "note": "No later run starts while this file exists. Nothing was changed back: report to the user."}, indent=1), encoding="utf-8")
    return changes


def stopped(run_dir: Path) -> dict[str, Any] | None:
    f = Path(run_dir) / STOP_FILE
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None
