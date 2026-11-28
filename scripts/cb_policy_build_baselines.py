#!/usr/bin/env python3
"""Write pi_0 and g03 as policy functions (survival_policy_functions_e5.md, section 7). Spends nothing.

    uv run python scripts/cb_policy_build_baselines.py --pi0-src <old pi_0 skills> --g03-src <old g03 skills> \
        --pi0-out configs/cb_skills_pi0 --g03-out configs/cb_skills_g03 --fixed configs/cb_policy_pi0

The sources are the documents of the trigger-and-parameter form (pi_0 as of commit 87571c4; g03 of evolution e4).
Their header rules become ``decide``, their compaction settings and summary instruction become ``compact``, their
texts for the executor become ``remind``; the prose sections are copied as they are (``Reading the readout`` is part
of the executor's system prompt and must not change). ``--fixed``: the fixed copy of pi_0's three functions (the
fallback); its hashes are printed for ``survival.cb_policy.PI0_SHA256``. ``--cap``: another summary cap for the g03
functions (the positive control's variant that reaches the cap on a short stream).
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OTHER = ("subagent-handoff", "review-repair-dispatch", "budget-approval", "completion-check")
KEEP = "What to keep when compacting"

DECIDE = '''def decide(state):
    scratch = state["scratch"]
    done = state["step_actions"]
    if len(done) == 0:
        was = scratch.get("reminder_on", 0)
        now = 0
        if state["context"] >= {remind}:
            now = 1
        scratch["reminder_on"] = now
        if now == 1 and was == 0:
            return "remind"
    if "compact" not in done and state["context"] >= {trigger}:
        return "compact"
    return "none"
'''

REMIND = '''def remind(state):
    if state["just_compacted"]:
        return {after}
    return {before}
'''

HEAD = '''def compact(messages, state, tools):
    starts = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    limit = {share} * state["window"]
    keep = 0
    for k in range(1, len(starts) + 1):
        if sum([m["tokens"] for m in messages[starts[-k]:]]) > limit:
            break
        keep = k
    keep = max(keep, 1)
    if len(starts) <= keep:
        return messages
    cut = starts[-keep]
    instruction = {instruction}

    def render(turns):
        parts = []
        for m in turns:
            text = m["content"]
            for c in m["commands"]:
                text = text + "\\n[command] " + c
            parts.append("## " + m["role"] + "\\n" + text)
        return "\\n\\n".join(parts)

'''

REWRITE = HEAD + '''    summary = tools.summarize(render(messages[2:cut]), instruction, state["summary_max_tokens"])
    return messages[:2] + [{{"summary": True, "content": summary}}] + messages[cut:]
'''

CAPPED = HEAD + '''    def tokens(x):
        return tools.count_tokens(x)

    def split_oldest(text, keep_tokens):
        lines = text.split("\\n")
        k = len(lines)
        while k > 0 and tokens("\\n".join(lines[k - 1:])) <= keep_tokens:
            k = k - 1
        return ["\\n".join(lines[:k]), "\\n".join(lines[k:])]

    def cut_to(text, room):
        lines = text.split("\\n")
        k = len(lines)
        while k > 0 and tokens("\\n".join(lines[:k])) > room:
            k = k - 1
        return "\\n".join(lines[:k])

    cap = max(1, int({cap} * state["window"]))
    turns = messages[2:cut]
    previous = None
    if len(turns) > 0 and turns[0]["summary"]:
        previous = turns[0]["content"].split("\\n", 1)[-1]
        turns = turns[1:]
    new = tools.summarize(render(turns), instruction, state["summary_max_tokens"])
    text = new
    if previous is not None:
        carried = previous.rstrip("\\n")
        if tokens(carried + "\\n\\n" + new) > cap:
            halves = split_oldest(carried, cap // 2)
            old = halves[0]
            tail = halves[1]
            pieces = [tail]
            if old.strip() != "":
                short = tools.summarize("## user\\n[Context compacted: summary of your earlier work in this session]\\n" + old,
                                        instruction, state["summary_max_tokens"])
                room = cap - tokens(tail + "\\n\\n" + new)
                fit = short
                if tokens(short) > room:
                    fit = cut_to(short, max(0, room))
                pieces = [fit, tail]
            carried = "\\n\\n".join([x for x in pieces if x.strip() != ""])
            if tokens(carried + "\\n\\n" + new) > cap:
                carried = split_oldest(carried, max(0, cap - tokens(new) - 2))[1]
        if carried.strip() != "":
            text = carried + "\\n\\n" + new
    return messages[:2] + [{{"summary": True, "content": text}}] + messages[cut:]
'''

_FRONT = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.S)


def lit(text: str) -> str:
    """A Python string literal of ``text``, one source line per line of the text."""
    lines = text.split("\n")
    parts = [repr(ln + ("\n" if i < len(lines) - 1 else "")) for i, ln in enumerate(lines)]
    return "(" + ("\n" + " " * 19).join(parts) + ")"


def sections(body: str) -> dict[str, str]:
    from survival.skills import split_sections
    return split_sections(body)


def functions(src: Path, cap: float | None = None) -> dict[str, str]:
    docs = {n: _FRONT.match((src / n / "SKILL.md").read_text(encoding="utf-8").strip() + "\n") for n in ("memory-compaction", "token-reminder")}
    head = {n: yaml.safe_load(m.group(1)) for n, m in docs.items()}
    sec = {n: sections(m.group(2)) for n, m in docs.items()}
    (tc,) = head["memory-compaction"]["triggers"]
    (tr,) = head["token-reminder"]["triggers"]
    assert tc["action"] == "framework_compaction" and tc.get("mode") == "while" and tr["action"] == "remind" and tr.get("mode", "once") == "once"
    assert not head["token-reminder"]["params"].get("repeat") and not head["memory-compaction"]["params"].get("use_memory")
    num = lambda t: float(re.fullmatch(r"context >= ([0-9.]+)", t["when"]).group(1))  # noqa: E731
    p = head["memory-compaction"]["params"]
    carry = p.get("carry_previous_summary", "rewrite")
    assert carry in ("rewrite", "verbatim_capped")
    said = lambda n: f"{sec[n]['What to do']}\n\nHow to tell it worked: {sec[n]['Checking it worked']}"  # noqa: E731
    body = REWRITE if carry == "rewrite" else CAPPED
    return {"decide": DECIDE.format(remind=num(tr), trigger=num(tc)),
            "compact": body.format(share=float(p["keep_recent_share"]), instruction=lit(sec["memory-compaction"][KEEP]),
                                   cap=float(cap if cap is not None else p.get("summary_cap", 0.25))),
            "remind": REMIND.format(after=lit(said("memory-compaction")), before=lit(said("token-reminder")))}


def document(src: Path, name: str, fns: dict[str, str]) -> str:
    m = _FRONT.match((src / name / "SKILL.md").read_text(encoding="utf-8").strip() + "\n")
    head = yaml.safe_load(m.group(1))
    body = m.group(2)
    cut = body.find(f"## {KEEP}")
    if cut >= 0:
        body = body[:cut]
    front = f"---\nname: {name}\ndescription: {head['description']}\ntriggers: []\nparams: {{}}\n---\n"
    code = "".join(f"\n```python\n{fns[n]}```\n" for n in fns)
    return front + body.rstrip("\n") + "\n\n## Functions\n" + code


def write(src: Path, out: Path, cap: float | None = None) -> dict[str, str]:
    fns = functions(src, cap)
    texts = {"memory-compaction": document(src, "memory-compaction", {k: fns[k] for k in ("decide", "compact")}),
             "token-reminder": document(src, "token-reminder", {"remind": fns["remind"]})}
    for n in OTHER:
        texts[n] = (src / n / "SKILL.md").read_text(encoding="utf-8")
    for n, t in texts.items():
        (out / n).mkdir(parents=True, exist_ok=True)
        (out / n / "SKILL.md").write_text(t, encoding="utf-8")
    return fns


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pi0-src")
    ap.add_argument("--g03-src")
    ap.add_argument("--pi0-out")
    ap.add_argument("--g03-out")
    ap.add_argument("--fixed")
    ap.add_argument("--cap", type=float)
    a = ap.parse_args()
    if a.pi0_src and a.pi0_out:
        fns = write(Path(a.pi0_src), Path(a.pi0_out))
        if a.fixed:
            d = Path(a.fixed)
            d.mkdir(parents=True, exist_ok=True)
            for n, src in fns.items():
                (d / f"{n}.py").write_text(src, encoding="utf-8")
                print(f'    "{n}": "{hashlib.sha256(src.encode()).hexdigest()}",')
    if a.g03_src and a.g03_out:
        write(Path(a.g03_src), Path(a.g03_out), a.cap)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
