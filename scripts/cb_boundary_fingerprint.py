#!/usr/bin/env python3
"""Fingerprints of the fixed parts of the ContextBench setting (survival_policy_functions_e5.md, sections 2 and 9.2).

    uv run python scripts/cb_boundary_fingerprint.py --out outputs/cb_policy/boundary_before.json
    uv run python scripts/cb_boundary_fingerprint.py --compare outputs/cb_policy/boundary_before.json

Per file: sha256 of its bytes. Per entry (a function, a class or a method named below): sha256 of its source lines.
The sealed directory is fingerprinted as one digest over the names, sizes and contents of its files (nothing of it
is printed or copied). Spends nothing, starts no agent.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# group -> {file: [entries]}; an empty list: the whole file is the boundary
BOUNDARY: dict[str, dict[str, list[str]]] = {
    "scoring": {
        "src/survival/cb.py": ["wire", "count", "snapshot", "grade", "turn_source"],
        "src/survival/cb_agent.py": ["StreamAgent._snapshot", "StreamAgent.on_send", "StreamAgent.before_rewrite",
                                     "StreamAgent.final_snapshot"],
    },
    "accounting": {
        "src/survival/ledger.py": [],
        "src/survival/context.py": [],
        "src/survival/cb_run.py": ["run", "digest", "make_summarizer", "retention", "retention_pair", "retention_stats",
                                   "retention_from_snapshots", "summary_problem", "record_message"],
        "src/survival/cb_agent.py": ["StreamWindow", "StreamAgent.record", "StreamAgent.compact", "DiskWatch"],
        "src/survival/agents.py": ["ManagedAgent.query", "ManagedAgent.compact", "ManagedAgent.record"],
    },
    "readout": {
        "src/survival/planner.py": ["build_state", "readout"],
        "src/survival/cb_agent.py": ["StreamAgent.state", "StreamAgent.readout_line"],
        "src/survival/agents.py": ["ManagedAgent.readout_line"],
    },
    "sealed": {
        "src/survival/cb.py": ["ensure", "sealed_dir", "check_seed", "check_level", "instance", "Instance"],
        "configs/contextbench.yaml": [],
    },
    "sandbox": {
        **{str(p.relative_to(ROOT)): [] for p in sorted((ROOT / "src" / "orchestra" / "sandbox").glob("*.py"))},
        "configs/sandbox.yaml": [],
        "configs/site.yaml": [],            # the machine's paths, ports and users (2026-12-02)
        "src/orchestra/site.py": [],
        "src/survival/round.py": ["OwnedEnvironment"],
    },
    "executor_loop": {
        "src/survival/agents.py": [],
        "src/survival/cb_agent.py": [],
        "src/survival/memory.py": [],
    },
    "prompts": {
        "src/survival/cb_run.py": ["system_text", "role", "has_memory_file"],
        "src/survival/cb.py": ["marker_paragraph", "texts"],
        **{str(p.relative_to(ROOT)): [] for p in sorted((ROOT / "configs" / "roles_cb").glob("*.md"))},
    },
    "drivers": {
        "scripts/cb_run.py": [],
    },
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entries(path: Path) -> dict[str, str]:
    src = path.read_text(encoding="utf-8")
    lines = src.splitlines(keepends=True)
    out: dict[str, str] = {}

    def walk(body: list[ast.stmt], prefix: str) -> None:
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                first = min([n.lineno, *[d.lineno for d in n.decorator_list]])
                out[prefix + n.name] = sha("".join(lines[first - 1:n.end_lineno]).encode())
                if isinstance(n, ast.ClassDef):
                    walk(n.body, prefix + n.name + ".")

    walk(ast.parse(src).body, "")
    return out


def sealed() -> dict[str, object]:
    d = ROOT / "sealed" / "contextbench"
    h, n = hashlib.sha256(), 0
    for p in sorted(x for x in d.rglob("*") if x.is_file()):
        h.update(str(p.relative_to(d)).encode() + b"\0" + str(p.stat().st_size).encode() + b"\0" + sha(p.read_bytes()).encode() + b"\n")
        n += 1
    return {"files": n, "digest": h.hexdigest(), "mode": oct(d.stat().st_mode & 0o777)}


def contextbench() -> dict[str, str]:
    import yaml
    cfg = yaml.safe_load((ROOT / "configs" / "contextbench.yaml").read_text())["contextbench"]
    from orchestra import site as SITE
    path = str(SITE.get_path("paths.contextbench"))
    git = ["git", "-c", f"safe.directory={path}", "-C", path]
    return {"pinned": cfg["commit"], "head": subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "dirty": subprocess.run([*git, "status", "--porcelain"], capture_output=True, text=True).stdout.strip()}


def fingerprint() -> dict[str, object]:
    files: dict[str, dict[str, object]] = {}
    for group, fs in BOUNDARY.items():
        for f, names in fs.items():
            rec = files.setdefault(f, {"sha256": sha((ROOT / f).read_bytes()), "groups": [], "entries": {}})
            rec["groups"].append(group)
            if names:
                have = entries(ROOT / f)
                for nm in names:
                    rec["entries"][nm] = have[nm]
    for f in {f for fs in BOUNDARY.values() for f in fs if f.endswith(".py")}:      # every entry of a boundary file, for the diff
        files[f]["all_entries"] = entries(ROOT / f)
    return {"files": files, "sealed": sealed(), "contextbench": contextbench()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--compare")
    a = ap.parse_args()
    now = fingerprint()
    if a.out:
        Path(a.out).write_text(json.dumps(now, indent=1, sort_keys=True), encoding="utf-8")
    if not a.compare:
        for f, rec in sorted(now["files"].items()):
            print(f"{rec['sha256'][:16]}  {f}  [{', '.join(rec['groups'])}]" + (f"  entries: {', '.join(rec['entries'])}" if rec["entries"] else ""))
        print("sealed:", now["sealed"])
        print("contextbench:", now["contextbench"])
        return 0
    old = json.loads(Path(a.compare).read_text())
    changed = 0
    for f, rec in sorted(old["files"].items()):
        new = now["files"].get(f)
        if new is None:
            print(f"MISSING  {f}")
            changed += 1
        elif new["sha256"] == rec["sha256"]:
            print(f"same     {f}")
        else:
            changed += 1
            a_, b_ = rec.get("all_entries", {}), new.get("all_entries", {})
            diff = sorted(k for k in set(a_) | set(b_) if a_.get(k) != b_.get(k))
            marked = sorted(k for k in rec["entries"] if new["entries"].get(k) != rec["entries"][k])
            print(f"CHANGED  {f}\n           entries that differ: {', '.join(diff) or '(only code outside every entry)'}"
                  f"\n           of them boundary entries: {', '.join(marked) or 'none'}")
    for k in ("sealed", "contextbench"):
        print(f"{'same    ' if old[k] == now[k] else 'CHANGED '} {k}")
        changed += old[k] != now[k]
    print(f"{changed} changed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
