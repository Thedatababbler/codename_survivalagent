#!/usr/bin/env python3
"""Write the control group "informed summary" (user decision 2026-12-03). Spends nothing.

    uv run python scripts/cb_build_informed_summary.py [--out configs/cb_skills_informed]

pi_0's documents (``configs/cb_skills_pi0``) with one change made by hand: in ``compact``, the text handed to
``tools.summarize`` begins with the task description, word for word and whole -- the same expression e6's g01 uses at
the corresponding place (``"Original task:\\n" + messages[1]["content"] + "\\n\\n"``; ``messages[1]`` is the task
description, the second of the two fixed messages). The code of the function is otherwise the fixed copy of pi_0
(``configs/cb_policy_pi0/compact.py``); not one other character of any document changes.

What this group does and does not test (docs/CONTEXTBENCH.md section 29): the harness already places the task
description in the user message of every summary call of every group, under "# The agent's task"
(``survival.cb_policy.record_text``). So with this change the summary call reads the task description twice: once
where the harness puts it, once at the head of the conversation to replace. g01 does the same. The group separates
that one step from everything else g01 changed.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from survival import cb_evolve as EVO  # noqa: E402
from survival import cb_policy as POLICY  # noqa: E402
from survival.skills import load_skillset  # noqa: E402

PI0 = ROOT / "configs" / "cb_skills_pi0"
OUT = ROOT / "configs" / "cb_skills_informed"

OLD = "tools.summarize(render(messages[2:cut]), "
ADDED = '"Original task:\\n" + messages[1]["content"] + "\\n\\n" + '          # as in e6's g01
NEW = "tools.summarize(" + ADDED + "render(messages[2:cut]), "


def informed_compact() -> str:
    src = POLICY.pi0_sources()["compact"]
    if src.count(OLD) != 1:
        raise SystemExit("compact: no single summary call to change")
    return src.replace(OLD, NEW)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    new = informed_compact()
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
    print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}: changed {sorted(changed)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
