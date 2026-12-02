"""The machine's configuration (``configs/site.yaml``): paths, ports, identities, model services, slurm.

One file for everything that differs between machines (docs/survival_local_handoff.md 2.1). ``get("a.b.c")`` returns
a value or raises ``SiteConfigError``: a missing value is never guessed. ``SURVIVAL_SITE_CONFIG`` names another file.
``env(name)`` reads a variable from the environment, then from the file ``model.env_file`` names (the project's
``.env``, never committed); it raises when the variable is in neither.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "configs" / "site.yaml"
ENV = "SURVIVAL_SITE_CONFIG"
_CACHE: dict[str, Any] = {}


class SiteConfigError(RuntimeError):
    """A value the code needs is not in the site configuration (or the file is missing)."""


def path() -> Path:
    return Path(os.environ.get(ENV) or DEFAULT)


def load(refresh: bool = False) -> dict[str, Any]:
    p = path()
    key = str(p)
    if refresh or key not in _CACHE:
        if not p.is_file():
            raise SiteConfigError(f"{p}: the site configuration is missing")
        _CACHE[key] = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return _CACHE[key]


_MISSING = object()


def get(dotted: str, default: Any = _MISSING) -> Any:
    node: Any = load()
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            if default is not _MISSING:
                return default
            raise SiteConfigError(f"{path()}: `{dotted}` is not set")
        node = node[part]
    return node


def get_path(dotted: str) -> Path:
    v = get(dotted)
    if not isinstance(v, str) or not v.strip():
        raise SiteConfigError(f"{path()}: `{dotted}` is not a path")
    return Path(expand(v))


def expand(text: str) -> str:
    """``{repo}`` and ``{sealed_archive_dir}`` in a configured path."""
    out = str(text).replace("{repo}", str(ROOT))
    if "{sealed_archive_dir}" in out:
        out = out.replace("{sealed_archive_dir}", str(get("sandbox.sealed_archive_dir")))
    return out


def env_file() -> Path | None:
    name = get("model.env_file", "")
    if not name:
        return None
    p = Path(name)
    return p if p.is_absolute() else ROOT / p


def env(name: str) -> str:
    """The variable ``name``: from the environment, else from the env file. Raises when it is in neither."""
    v = (os.environ.get(name) or "").strip()
    if v:
        return v
    f = env_file()
    if f is not None and f.is_file():
        for line in f.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\s*(?:export\s+)?([A-Z_][A-Z0-9_]*)\s*=\s*(.*?)\s*$", line)
            if m and m.group(1) == name and not line.lstrip().startswith("#"):
                v = m.group(2).strip("'\"")
                if v:
                    return v
    raise SiteConfigError(f"the environment variable {name} is not set (and not in {f})")
