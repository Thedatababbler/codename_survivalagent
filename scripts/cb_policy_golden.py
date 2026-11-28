#!/usr/bin/env python3
"""Deterministic runs for the word-for-word comparison of the fixed code path and the function path
(survival_policy_functions_e5.md, section 7.3). Spends nothing: a scripted model, replayed summaries.

    <python> scripts/cb_policy_golden.py --skills pi0=<dir> --skills g03=<dir> --out <file.json>

Works on the code before the change (commit 87571c4: triggers and parameters) and after it (functions): the same
script, the same scripted commands, the same stored summary replies in the same order. For every run it records the
sha256 of every ``context_snapshots/turn-NNNN.json``, of every summary call's messages, and the accounting figures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orchestra.sandbox.guard import require_sandbox  # noqa: E402
from survival import cb as CB  # noqa: E402
from survival import cb_run as RUN  # noqa: E402
from survival.skills import load_skillset  # noqa: E402

SEED = 999001
INSTANCES = (("kv_store", "R1000"), ("log_triage", "L1600"), ("needle_retention", "K4-C24"), ("sudoku_sketchpad", "t30"))
READY = "echo READY_FOR_NEXT_OP"
SIZES = (9000, 9000, 2000, 5000, 9000, 9000, 9000, 3000)
WORDS = "amber birch cedar delta ember flint grove harbor inlet juniper kestrel lumen".split()


def stored_reply(i: int) -> str:
    """The i-th stored summary reply (several lines, of different lengths)."""
    n = (6, 40, 12, 80, 20)[i % 5]
    return "\n".join(f"note {i}.{j}: " + " ".join(WORDS[(i + j + k) % len(WORDS)] for k in range(8 + (i + j) % 9)) for j in range(n))


class Scripted:
    def __init__(self):
        self.n = 0

    def query(self, messages, **kw):
        from contextbench.tokens import count_text
        per = count_text("zebra orbit meadow cobalt\n" * 50) / 50
        if self.n % 2 == 0:
            cmd = f"python3 -c \"print('zebra orbit meadow cobalt\\n' * {int(SIZES[(self.n // 2) % len(SIZES)] / per)})\""
        else:
            cmd = READY
        self.n += 1
        return {"role": "assistant", "content": "", "extra": {"actions": [{"command": cmd}], "response": {"usage": {
            "prompt_tokens": CB.count(messages), "completion_tokens": 10}}}}

    def format_message(self, **kw):
        return dict(kw)

    def format_observation_messages(self, message, outputs, template_vars=None):
        return [{"role": "user", "content": f"<returncode>{o['returncode']}</returncode>\n{o['output']}"} for o in outputs]

    def get_template_vars(self, **kw):
        return {}

    def serialize(self):
        return {"info": {"config": {"model": {"model_name": "scripted"}}}}


def one(family: str, level: str, skills, out_root: Path, model=None) -> dict:
    calls: list[str] = []

    def complete(msgs, **kw):
        calls.append(hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest())
        return stored_reply(len(calls) - 1), len(json.dumps(msgs)), 50

    r = RUN.run(family, level, SEED, arm="evolved", round_id="golden", cfg=RUN.RunConfig(tokens=30_000_000), agent_model=model or Scripted,
                complete=complete, skills=skills, skills_id="x", out_root=out_root)
    rd = out_root / "golden" / r["run"]
    snaps = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((rd / "agent" / "context_snapshots").glob("turn-*.json"))}
    counts = {k: v for k, v in r["counts"].items() if k != "summary_cap_cuts"}
    led = json.loads((rd / "ledger.json").read_text())
    return {"snapshots": snaps, "summary_calls": calls, "reward": r["reward"], "exit_status": r["exit_status"],
            "terminated_by": r["terminated_by"], "ops": [r["ops_delivered"], r["ops_total"]],
            "tokens": r["tokens"], "counts": counts, "summary_cap_cuts": r["counts"].get("summary_cap_cuts"),
            "summary_retention": r["summary_retention"], "context": r["context"],
            "fired": [[f["tick"], f["skill"], f["action"], f["state"]] for f in r["planner_fired"]],
            "events": [{k: v for k, v in e.items()} for e in r["events"]],
            "ledger": {k: led.get(k) for k in ("used", "compressions", "rollbacks")},
            "policy": r.get("policy"), "run": r["run"],
            "summary_log": [{k: v for k, v in json.loads(x).items() if k != "tries"} for x in (rd / "summaries.jsonl").read_text().splitlines()]
            if (rd / "summaries.jsonl").is_file() else [],
            "policy_log": [json.loads(x) for x in (rd / "policy_log.jsonl").read_text().splitlines()] if (rd / "policy_log.jsonl").is_file() else [],
            "texts": sorted({str(m.get("content") or "")[:400] for p in (rd / "agent" / "context_snapshots").glob("turn-*.json")
                             for m in json.loads(p.read_text())["messages"] if str(m.get("content") or "").startswith("[planner:")})}


COMPARED = ("snapshots", "summary_calls", "reward", "exit_status", "terminated_by", "ops", "tokens", "counts", "summary_retention",
            "context", "fired", "events", "ledger")


def run_set(skill_dirs: dict[str, str | Path], instances=INSTANCES, show=print) -> dict[str, dict]:
    require_sandbox("policy golden runs")
    CB.ensure()
    (ROOT / "outputs" / "sandbox").mkdir(parents=True, exist_ok=True)
    out_root = Path(tempfile.mkdtemp(prefix="golden-", dir=ROOT / "outputs" / "sandbox"))
    res: dict[str, dict] = {}
    try:
        for name, d in skill_dirs.items():
            skills = load_skillset(d)
            for fam, lv in instances:
                x = res[f"{name}:{fam}:{lv}"] = one(fam, lv, skills, out_root)
                show(f"{name} {fam} {lv} snapshots {len(x['snapshots'])} compactions {x['counts']['compactions']} reminders "
                     f"{x['counts']['reminders']} summary calls {x['counts']['summary_calls']} rollbacks {x['counts']['rollbacks']} {x['exit_status']}")
    finally:
        shutil.rmtree(out_root, ignore_errors=True)
    return res


def differences(old: dict, new: dict) -> list[str]:
    """The fields of one run that differ between the two code paths ('' list: word for word the same)."""
    return [k for k in COMPARED if old.get(k) != new.get(k)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skills", action="append", required=True, help="name=dir (repeatable)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = run_set(dict(spec.split("=", 1) for spec in a.skills), show=lambda t: print(t, flush=True))
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
