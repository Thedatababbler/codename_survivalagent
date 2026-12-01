#!/usr/bin/env python3
"""Write the control group "manual instruction" (user decision 2026-11-30). Spends nothing.

    uv run python scripts/cb_build_manual_instruction.py [--out configs/cb_skills_manual]

pi_0's documents (``configs/cb_skills_pi0``) with one change: in ``compact``, the summary instruction is replaced by
the text the user wrote (``INSTRUCTION`` below, word for word). The code of the function is the fixed copy of pi_0
(``configs/cb_policy_pi0/compact.py``); nothing else in any document changes. The new function passes the same
checks as a function an evolver sends (``survival.cb_policy.function_problems``) before it is written.
"""

from __future__ import annotations

import argparse
import ast
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from survival import cb_evolve as EVO  # noqa: E402
from survival import cb_policy as POLICY  # noqa: E402
from survival.skills import load_skillset  # noqa: E402

PI0 = ROOT / "configs" / "cb_skills_pi0"
OUT = ROOT / "configs" / "cb_skills_manual"

# the user's text, 2026-11-30, with its line breaks
INSTRUCTION = ("Summarize the conversation so far so that work can continue from the summary alone.\n"
               "Be thorough rather than brief. Keep every specific fact, name, number, identifier and\n"
               "exact wording that might be needed later, copying them verbatim. Keep the current state\n"
               "of the work and anything still unfinished. Leave out only greetings, repetition and\n"
               "commentary that carries no information.")


def instruction_span(source: str) -> tuple[int, int, str]:
    """(start, end, text) of the value assigned to ``instruction`` in a ``compact`` source: character offsets."""
    hits = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Assign) and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "instruction"]
    if len(hits) != 1 or not isinstance(hits[0].value, ast.Constant) or not isinstance(hits[0].value.value, str):
        raise SystemExit("compact: no single text assigned to `instruction`")
    v = hits[0].value
    lines = source.splitlines(keepends=True)
    at = lambda line, col: sum(len(x) for x in lines[:line - 1]) + len(lines[line - 1].encode()[:col].decode())  # noqa: E731
    start, end = at(v.lineno, v.col_offset), at(v.end_lineno, v.end_col_offset)
    if source[start - 1] == "(" and source[end] == ")":          # the brackets around the joined pieces
        start, end = start - 1, end + 1
    return start, end, v.value


def literal(text: str) -> str:
    """The text as joined pieces, one per line, laid out as in pi_0's function."""
    pieces = text.split("\n")
    rows = [repr(p + ("\n" if i < len(pieces) - 1 else "")) for i, p in enumerate(pieces)]
    return "(" + ("\n" + " " * 19).join(rows) + ")"


def manual_compact() -> str:
    src = POLICY.pi0_sources()["compact"]
    start, end, _ = instruction_span(src)
    return src[:start] + literal(INSTRUCTION) + src[end:]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    new = manual_compact()
    problems = POLICY.function_problems("compact", new, EVO.FORBIDDEN)
    if problems:
        print("\n".join(problems))
        return 1
    texts = load_skillset(PI0).texts()
    changed = EVO.splice(texts, {"compact": new})
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(PI0, out)
    for doc, text in changed.items():
        (out / doc / "SKILL.md").write_text(text, encoding="utf-8")
    load_skillset(out)
    print(f"wrote {out.relative_to(ROOT)}: changed {sorted(changed)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
