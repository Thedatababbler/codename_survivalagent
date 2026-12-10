#!/usr/bin/env python3
"""The diagnostic group "g08 without the sub-agent" of the test after e9 (user decision 2026-12-11;
docs/CONTEXTBENCH.md section 34): configs/cb_skills_e9_g08_nospawn is configs/cb_skills_e9_g08 with one change --
`handoff` does not call `tools.spawn`. Everything before the call is as it was (the same conditions decide whether
the context is rewritten); what depended on the result (its being there, its size, its place in the new context) is
left out. The group runs with `--diagnostic-rewrite-without-subagent`: it is not a policy that keeps the rules.

    python scripts/cb_build_e9_nospawn.py [--check]

Do not edit the built directory by hand.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC, DST = ROOT / "configs" / "cb_skills_e9_g08", ROOT / "configs" / "cb_skills_e9_g08_nospawn"
DOC = "subagent-handoff/SKILL.md"
OLD = '''    result = tools.spawn(brief, "", budget, 1, 0, "cheap", instruction)
    if not result or not result.startswith("[Sub-agent result]\\n") or not result.partition("\\n")[2].strip():
        return messages
    result_size = tools.count_tokens(result)
    if retained + size + result_size >= window or new_size + result_size >= 0.65 * displaced:
        return messages
'''
NEW = '''    if retained + size >= window or new_size >= 0.65 * displaced:
        return messages
'''
OLD_END = '''    return messages[:2] + [{"summary": True, "content": content},
                           {"summary": True, "content": result}] + messages[cut:]
'''
NEW_END = '''    return messages[:2] + [{"summary": True, "content": content}] + messages[cut:]
'''


def built() -> str:
    text = (SRC / DOC).read_text(encoding="utf-8")
    for a in (OLD, OLD_END):
        if text.count(a) != 1:
            raise SystemExit("g08's handoff is not what this script was written for")
    return text.replace(OLD, NEW).replace(OLD_END, NEW_END)


def main() -> int:
    if "--check" in sys.argv:
        same = (DST / DOC).read_text(encoding="utf-8") == built() and all(
            (DST / p.relative_to(SRC)).read_bytes() == p.read_bytes() for p in SRC.rglob("*") if p.is_file() and str(p.relative_to(SRC)) != DOC)
        print("as built" if same else "DIFFERS from what the script builds")
        return 0 if same else 1
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST)
    (DST / DOC).write_text(built(), encoding="utf-8")
    print(DST)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
