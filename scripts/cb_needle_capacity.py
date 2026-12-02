#!/usr/bin/env python3
"""How much a needle_retention instance asks the agent to keep. Spends nothing; prints numbers only.

    uv run python scripts/cb_needle_capacity.py K4-C24:1001 K8-C48:3001 ...

Reads the sealed answers (``gold.json``) and prints, per instance, counts only: the number of lines to keep, their
tokens as plain text (o200k_base, the tokenizer of the trigger and of the overflow check), the share of the window
(budget 32,768) and of the usable window (30,720), and the stream's size. No line, tag or word of an instance is
printed (sealing rules, docs/CONTEXTBENCH.md).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from survival import cb as CB  # noqa: E402


def main() -> int:
    import tiktoken
    enc = tiktoken.get_encoding("o200k_base")
    budget, reserve = CB.budget()
    for spec in sys.argv[1:]:
        level, seed = spec.split(":")
        inst = CB.instance("needle_retention", level, int(seed), generate=False)
        gold = json.loads((inst.path / "gold.json").read_text(encoding="utf-8"))
        lines = gold["answer_lines"]
        kept = len(enc.encode("\n".join(lines)))
        meta = inst.meta()
        print(json.dumps({"level": level, "seed": int(seed), "lines_to_keep": len(lines), "kept_tokens_o200k": kept,
                          "tokens_per_line": round(kept / len(lines), 1), "share_of_window": round(kept / budget, 3),
                          "share_of_usable": round(kept / (budget - reserve), 3), "stream_tokens": meta["stream_tokens"],
                          "ops": meta["n_ops"], "pressure": meta["pressure"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
