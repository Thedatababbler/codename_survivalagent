#!/usr/bin/env python3
"""Write the skill sets of the two fixed groups that may hand off (user decision 2026-12-03). Spends nothing.

    uv run python scripts/cb_build_constraint_groups.py

- ``configs/cb_skills_handoff_only``: pi_0's documents with the fixed rule's ``decide`` and ``handoff``;
- ``configs/cb_skills_both``: e6 g01's documents with g01's ``decide`` extended by the rule's condition, and the rule's ``handoff``.

The rule is in ``configs/cb_handoff_rule/`` (written by hand). Each function passes the checks of a function an
evolver sends before it is written; nothing else of a document changes.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from survival import cb_evolve as EVO  # noqa: E402
from survival import cb_policy as POLICY  # noqa: E402
from survival.skills import load_skillset  # noqa: E402

RULE = ROOT / "configs" / "cb_handoff_rule"
GROUPS = {"cb_skills_handoff_only": ("cb_skills_pi0", "decide_handoff_only.py"), "cb_skills_both": ("cb_skills_e6_g01", "decide_both.py")}


def sources(decide_file: str) -> dict[str, str]:
    return {"decide": (RULE / decide_file).read_text(encoding="utf-8"), "handoff": (RULE / "handoff.py").read_text(encoding="utf-8")}


def main() -> int:
    for out_name, (base, decide_file) in GROUPS.items():
        new = sources(decide_file)
        problems = [p for n, src in new.items() for p in POLICY.function_problems(n, src, EVO.FORBIDDEN)]
        if problems:
            print("\n".join(problems))
            return 1
        out = ROOT / "configs" / out_name
        texts = load_skillset(ROOT / "configs" / base).texts()
        changed = EVO.splice(texts, new)
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(ROOT / "configs" / base, out)
        for doc, text in changed.items():
            (out / doc / "SKILL.md").write_text(text, encoding="utf-8")
        POLICY.functions_of(load_skillset(out))
        print(f"wrote configs/{out_name}: {base} with {sorted(new)} of the fixed rule (documents changed: {sorted(changed)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
