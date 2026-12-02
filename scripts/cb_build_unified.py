#!/usr/bin/env python3
"""Put a skill set on the unified interface (user decision 2026-12-02): the two functions it does not carry yet are
added as the fixed ones, which do nothing (``observe`` returns the output, ``handoff`` the messages). Nothing else of
a document changes; a document that carries them already is left as it is. Spends nothing.

    uv run python scripts/cb_build_unified.py                 # pi_0 in place; e5's g06 -> configs/cb_skills_e6_parent

The parent of e6 is e5's g06 as it was evaluated (``outputs/cb_evo/e5/combos/g06``), copied and extended.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from survival import cb_policy as POLICY  # noqa: E402
from survival.skills import load_skillset  # noqa: E402

PI0 = ROOT / "configs" / "cb_skills_pi0"
G06 = ROOT / "outputs" / "cb_evo" / "e5" / "combos" / "g06"
PARENT = ROOT / "configs" / "cb_skills_e6_parent"


def extend(skills_dir: Path) -> list[str]:
    """Adds the missing functions; returns the names it added."""
    fixed = POLICY.pi0_sources()
    have = POLICY.functions_of(load_skillset(skills_dir))
    added = []
    for name in POLICY.EXTRA:
        if name in have:
            continue
        f = skills_dir / POLICY.HOME[name] / "SKILL.md"
        text = f.read_text(encoding="utf-8").rstrip("\n")
        if "\n## Functions" not in text:
            text += "\n\n## Functions"
        f.write_text(text + "\n\n```python\n" + fixed[name].strip("\n") + "\n```\n", encoding="utf-8")
        added.append(name)
    now = POLICY.functions_of(load_skillset(skills_dir))
    assert set(now) == set(POLICY.ALL) and all(now[n].strip() == have[n].strip() for n in have), "a function changed"
    return added


def main() -> int:
    print("pi_0:", extend(PI0) or "already on the unified interface")
    if not PARENT.is_dir():
        if not G06.is_dir():
            print(f"{G06}: e5's g06 is not on this machine; the parent of e6 was not built")
            return 1
        shutil.copytree(G06, PARENT)
    print("e6 parent (e5 g06):", extend(PARENT) or "already on the unified interface")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
