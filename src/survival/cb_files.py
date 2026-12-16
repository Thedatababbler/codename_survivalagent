"""What the executor of a run did with files, counted from its commands (user decision 2026-12-16, e10: a figure the
evolver is given as numbers only). Reads a run directory; changes nothing.

- a command that *writes* a file: a redirection into a file (not ``/dev/...``) or ``tee``;
- a command that *looks* into a file: a text tool (grep, awk, sed, cat, ...) with a file among its words, writing none;
- a look *without a result*: its exit code is not 0, or what it printed is empty once the lines that are only a
  marker (a line of the form ``<<<...>>>`` or a word in capitals with underscores) are left out.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from orchestra.sandbox import breach as B

READERS = {"grep", "awk", "sed", "cat", "head", "tail", "wc", "cut", "sort", "uniq", "rg", "python", "python3", "tr", "paste", "jq", "nl", "less"}
FILE_WORD = re.compile(r"[\w-]+\.(log|txt|tsv|csv|json|jsonl|db|dat|md)$|^[\w./-]*(log|store|kv|data|batch)[\w./-]*$")
MARKER = re.compile(r"^\s*(<<<[^>]*>>>|[A-Z][A-Z0-9_]{3,})\s*$")


def kind_of(command: str) -> str:
    """'write', 'look' or 'other' (a command that both writes and looks is 'write')."""
    write = look = False
    for toks in B._shell_commands(command):
        for i, t in enumerate(toks):
            if t in B._REDIRECTS and i + 1 < len(toks) and not toks[i + 1].startswith(("/dev/", "&")):
                write = True
        words = [t for t in toks if t not in B._REDIRECTS]
        if not words:
            continue
        prog = os.path.basename(words[0])
        if prog == "tee":
            write = True
        elif prog in READERS and any(not w.startswith("-") and FILE_WORD.search(w) for w in words[1:]):
            look = True
    return "write" if write else ("look" if look else "other")


def output_of(row: dict[str, Any]) -> str:
    out = row.get("output")
    if isinstance(out, dict):
        out = out.get("output") or ""
    return str(out or "")


def empty(text: str) -> bool:
    text = re.sub(r"</?(returncode|output)>", "", text)
    return not [ln for ln in text.splitlines() if ln.strip() and not MARKER.match(ln)]


def counts(run_dir: Path) -> dict[str, int]:
    """{"file_write_commands", "file_look_commands", "file_looks_without_result"} of the executor's commands."""
    f = Path(run_dir) / "executor" / "commands.jsonl"
    w = lk = none = 0
    for line in (f.read_text(encoding="utf-8", errors="replace").splitlines() if f.is_file() else []):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        k = kind_of(str(row.get("command") or ""))
        if k == "write":
            w += 1
        elif k == "look":
            lk += 1
            code = row.get("exit_code")
            if (code not in (0, None, "0")) or empty(output_of(row)):
                none += 1
    return {"file_write_commands": w, "file_look_commands": lk, "file_looks_without_result": none}
