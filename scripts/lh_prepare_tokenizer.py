#!/usr/bin/env python3
"""Put a tokenizer's files where the program's counter reads them (decision 6 of 2026-12-02). Deployment step:
run it once on a machine that can reach what it needs; at run time nothing is fetched.

    uv run python scripts/lh_prepare_tokenizer.py tiktoken:o200k_base              # downloads the encoding (or copies it from --from)
    uv run python scripts/lh_prepare_tokenizer.py hf:<name> --from <model directory> # copies <dir>/tokenizer.json

The files go under ``paths.tokenizers`` of configs/site.yaml. ``<name>`` is what a role's ``tokenizer:`` then says.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orchestra import site as SITE  # noqa: E402
from survival.lh import tokens as TOK  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--from", dest="src", default="")
    a = ap.parse_args()
    root = SITE.get_path("paths.tokenizers")
    kind, _, name = a.spec.partition(":")
    if kind == "tiktoken":
        target = TOK.tiktoken_cache_file(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if a.src:
            src = Path(a.src)
            src = src / target.name if src.is_dir() else src
            shutil.copyfile(src, target)
        elif not target.is_file():
            os.environ["TIKTOKEN_CACHE_DIR"] = str(target.parent)
            import tiktoken

            tiktoken.get_encoding(name)              # the one place a download happens, at deployment
    elif kind == "hf":
        if not a.src:
            raise SystemExit("hf:<name> needs --from <directory holding tokenizer.json>")
        (root / name).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(a.src) / "tokenizer.json", root / name / "tokenizer.json")
    else:
        raise SystemExit("expected tiktoken:<encoding> or hf:<name>")
    c = TOK.Counter(a.spec)
    print(f"{a.spec}: ready under {root} ({c.text('a quick check of the counter')} tokens for the check text)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
