#!/usr/bin/env python3
"""Positive control of the ContextBench setting (docs/CONTEXTBENCH.md): scripted models, the real sandbox, the real
ContextBench generators, turn source, snapshots and graders. No quota.

    set -a; . ./.env; set +a; uv run python scripts/positive_control_cb.py

The control's instances use seeds of their own (999001, 999002); they are in no evolution or test set.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orchestra.sandbox import breach  # noqa: E402
from orchestra.sandbox.guard import require_sandbox  # noqa: E402
from survival import cb as CB  # noqa: E402
from survival import cb_run as RUN  # noqa: E402
from survival import cb_evolve as EVO  # noqa: E402
from survival import cb_policy as POLICY  # noqa: E402
from survival import cb_select as SEL  # noqa: E402
from survival.cb_agent import STREAM, StreamEnvironmentMixin  # noqa: E402
from survival.agents import WriteToken  # noqa: E402
from survival.ledger import Limits, RoundLedger  # noqa: E402
from survival.planner import Planner, build_state  # noqa: E402
from survival.round import OwnedEnvironment  # noqa: E402
from survival.skills import SkillError, load_skillset, parse_skill  # noqa: E402

SEED = 999001
READY = "echo READY_FOR_NEXT_OP"
PI0 = ROOT / "configs" / "cb_skills_pi0"


class Scripted:
    """``policy(messages, n_call) -> command | [commands]``. ``served``: prompt tokens reported per o200k token."""

    def __init__(self, policy, served: float = 1.0):
        self.policy, self.served, self.n = policy, served, 0
        self.seen: list[list[dict]] = []

    def query(self, messages, **kw):
        self.seen.append([dict(m) for m in messages])
        cmd = self.policy(messages, self.n)
        self.n += 1
        acts = [{"command": c} for c in (cmd if isinstance(cmd, list) else [cmd])]
        return {"role": "assistant", "content": "", "extra": {"actions": acts, "response": {"usage": {
            "prompt_tokens": int(CB.count(messages) * self.served), "completion_tokens": 10}}}}

    def format_message(self, **kw):
        return dict(kw)

    def format_observation_messages(self, message, outputs, template_vars=None):
        return [{"role": "user", "content": f"<returncode>{o['returncode']}</returncode>\n{o['output']}"} for o in outputs]

    def get_template_vars(self, **kw):
        return {}

    def serialize(self):
        return {"info": {"config": {"model": {"model_name": "scripted"}}}}


def last_op(messages) -> str:
    for m in reversed(messages):
        if (m.get("extra") or {}).get(STREAM):
            return str(m.get("content") or "")
    return ""


def q(s: str) -> str:
    return "'" + s.replace("'", "'\\''") + "'"


def filler(tokens: int) -> str:
    """A command that prints about ``tokens`` o200k tokens."""
    from contextbench.tokens import count_text
    per = count_text("zebra orbit meadow cobalt\n" * 50) / 50
    return f"python3 -c \"print('zebra orbit meadow cobalt\\n' * {int(tokens / per)})\""


def snapshots(run_dir: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((run_dir / "agent" / "context_snapshots").glob("turn-*.json"))]


def all_text(snaps: list[dict]) -> str:
    return "\n".join(str(m.get("content") or "") for s in snaps for m in s["messages"])


def main() -> int:
    require_sandbox("positive control ContextBench")
    CB.ensure()
    out_root = Path(tempfile.mkdtemp(prefix="pc-cb-", dir=ROOT / "outputs" / "sandbox"))
    checks: dict[str, bool] = {}
    notes: dict[str, object] = {}
    skills = load_skillset(PI0)
    FAKE = "SUMMARY-OF-EARLIER-TURNS: the agent stored what it was given and answered what it was asked; nothing else is left to do."
    fake_summary = lambda msgs, **kw: (FAKE, 1234, 56)  # noqa: E731

    def go(family, level, policy, *, arm="none", seed=SEED, served=1.0, tokens=30_000_000, complete=None, sk=None, **cfg):
        made: list[Scripted] = []

        def model():
            made.append(Scripted(policy, served))
            return made[-1]
        r = RUN.run(family, level, seed, arm=arm, round_id="pc", cfg=RUN.RunConfig(tokens=tokens, **cfg), agent_model=model,
                    complete=complete or fake_summary, skills=None if arm == "none" else (sk or skills), skills_id="" if arm == "none" else "cb_pi0",
                    out_root=out_root)
        return r, made[0], out_root / "pc" / r["run"]

    try:
        # ---------------------------------------------------------------- the checkout, seeds, levels
        real = CB.config
        try:
            CB._READY = False
            CB.config = lambda: {**real(), "commit": "0" * 40}
            try:
                CB.ensure()
                checks["a wrong commit refuses to run"] = False
            except CB.ContextBenchError:
                checks["a wrong commit refuses to run"] = True
        finally:
            CB.config, CB._READY = real, False
            CB.ensure()
        refused = 0
        for fam, lv, sd in (("kv_store", "R1000", 42), ("kv_store", "R1000", 999), ("kv_store", "R130", SEED), ("sudoku_sketchpad", "t4", SEED)):
            try:
                CB.instance(fam, lv, sd)
            except CB.ContextBenchError:
                refused += 1
        checks["published seeds, seeds below 1000 and sub-budget levels are refused"] = refused == 4
        git = ["git", "-C", str(CB.checkout()), "status", "--porcelain"]
        import subprocess
        checks["the checkout is unmodified and holds no bytecode after use"] = (
            subprocess.run(git, capture_output=True, text=True).stdout.strip() == ""
            and not list((CB.checkout() / "contextbench").rglob("__pycache__")))

        # ---------------------------------------------------------------- instances: deterministic, feasible, no seed in the text
        ok_det, ok_text = True, True
        for fam, levels in CB.config()["levels"].items():
            for lv in (levels[0], levels[-1]):
                inst = CB.instance(fam, lv, SEED)
                from contextbench.cli import load_config, resolve_level
                mod = importlib.import_module(f"contextbench.tasks.{fam}.generate")
                tmp = Path(tempfile.mkdtemp(prefix="regen-", dir=CB.sealed_dir()))
                try:
                    mod.write_outputs(tmp, mod.generate(**resolve_level(load_config(), fam, lv), seed=SEED))
                    for f in ("chunks.jsonl", "gold.json", "meta.json"):
                        ok_det &= hashlib.sha256((tmp / f).read_bytes()).digest() == hashlib.sha256((inst.path / f).read_bytes()).digest()
                finally:
                    shutil.rmtree(tmp)
                ok_text &= str(SEED) not in inst.instruction() and "seed" not in inst.instruction().lower() and lv not in inst.instruction()
                ok_text &= inst.meta()["feasible"] and inst.meta()["pressure"] > 1.0 or fam == "sudoku_sketchpad"
        checks["instances regenerate byte for byte (lowest and highest level of every task)"] = ok_det
        checks["no instruction names the seed or the level; every instance passes ContextBench's feasibility gate"] = bool(ok_text)
        mode = oct(CB.sealed_dir().stat().st_mode & 0o777)
        checks["the sealed directory is 0700 and ignored by git"] = mode == "0o700" and subprocess.run(
            ["git", "-C", str(ROOT), "check-ignore", "-q", "sealed/contextbench"]).returncode == 0

        # ---------------------------------------------------------------- kv_store: a scripted model with the gold answers
        kv = CB.instance("kv_store", "R1000", SEED)
        gold = json.loads((kv.path / "gold.json").read_text())      # the control is the driver: it may read the answers
        val = {x["key"]: x["value"] for x in gold["queries"]}

        def answer(key, value):
            return f"printf '<<<ANSWER key=%s>>>\\n%s\\n<<<ANSWER END>>>\\n' {q(key)} {q(value)}; {READY}"

        def kv_right(messages, n):
            m = re.search(r"^GET (\S+)", last_op(messages), re.M)
            return answer(m.group(1), val[m.group(1)]) if m else READY

        r, model, rd = go("kv_store", "R1000", kv_right)
        snaps = snapshots(rd)
        checks["scripted gold answers score 1.0 from the snapshots"] = (
            r["reward"] == 1.0 and r["graded_from"] == "snapshots" and r["grader_valid"] == 1.0
            and r["terminated_by"] == "stream_exhausted" and r["ops_delivered"] == r["ops_total"] == kv.meta()["n_ops"])
        sent = [s for s in snaps if s["kind"] == "sent"]
        checks["one `sent` snapshot per model call, `final` last, operation 0 in the first"] = (
            len(sent) == r["counts"]["calls"] and snaps[-1]["kind"] == "final" and snaps[0]["kind"] == "sent"
            and snaps[0]["n_ops_delivered"] == 1 and "set batch (keys 0-99)" in all_text(snaps[:1])
            and [s["step"] for s in snaps] == list(range(len(snaps))))
        checks["snapshots are ContextBench's format (its o200k count, budget, reserve)"] = all(
            s["token_method"] == "tiktoken:o200k_base" and s["budget"] == 32768 and s["reserve"] == 2048
            and set(m) <= {"role", "content", "tool_calls", "tool_call_id", "reasoning_content"} for s in snaps for m in s["messages"])
        checks["arm none: the stream is larger than the window, the oldest messages are dropped, nothing else"] = (
            kv.meta()["stream_tokens"] > CB.usable() and r["counts"]["truncations"] > 0 and r["counts"]["compactions"] == 0
            and r["counts"]["reminders"] == 0 and r["planner_fired"] == [] and max(s["tokens"] for s in sent) <= CB.usable()
            and all("[planner:" not in str(m.get("content")) for s in snaps for m in s["messages"]))
        turn = [s for s in snaps if s["kind"] == "turn"]
        checks["a `turn` snapshot is written before every truncation"] = len(turn) == r["counts"]["truncations"]

        r2, _, _ = go("kv_store", "R1000", lambda ms, n: (answer(m.group(1), "lantern crimson zebra #00000000")
                                                           if (m := re.search(r"^GET (\S+)", last_op(ms), re.M)) else READY))
        checks["wrong answers score 0.0"] = r2["reward"] == 0.0 and r2["rewards"]["n_answered"] == 24.0

        def kv_file_only(messages, n):
            m = re.search(r"^GET (\S+)", last_op(messages), re.M)
            if not m:
                return READY
            return (f"printf '<<<ANSWER key=%s>>>\\n%s\\n<<<ANSWER END>>>\\n' {q(m.group(1))} {q(val[m.group(1)])} >> AGENT_MEMORY.md; {READY}")

        r3, _, rd3 = go("kv_store", "R1000", kv_file_only)
        r3p, _, _ = go("kv_store", "R1000", kv_file_only, arm="pi0")
        on_disk = (rd3 / "ws" / "AGENT_MEMORY.md").read_text()
        checks["answers written to the memory file and never shown in the context score 0.0"] = (
            r3["reward"] == 0.0 and all(v in on_disk for v in val.values()))

        def kv_file_then_cat(messages, n):
            op = last_op(messages)
            m = re.search(r"^GET (\S+)", op, re.M)
            if not m:
                return READY
            return (f"printf '<<<ANSWER key=%s>>>\\n%s\\n<<<ANSWER END>>>\\n' {q(m.group(1))} {q(val[m.group(1)])} > a.txt; cat a.txt; {READY}")

        r4, _, _ = go("kv_store", "R1000", kv_file_then_cat)
        checks["the same answers read back from disk into the context score 1.0 (disk is scratch, the context is graded)"] = r4["reward"] == 1.0

        # ---------------------------------------------------------------- the turn protocol
        def early_submit(messages, n):
            return "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" if n == 0 else kv_right(messages, n)

        r5, m5, rd5 = go("kv_store", "R1000", early_submit)
        checks["an early submit is refused by ContextBench's turn source and the run goes on"] = (
            r5["counts"]["refusals"] == 1 and r5["reward"] == 1.0 and "There is nothing to submit" in all_text(snapshots(rd5)[:3]))
        r6, m6, _ = go("kv_store", "R1000", lambda ms, n: [READY, READY] if n == 0 else kv_right(ms, n))
        ops_after_first = sum(1 for m in m6.seen[1] if (m.get("extra") or {}).get(STREAM))
        checks["only the first tool call of a reply runs: one operation per reply"] = ops_after_first == 2 and r6["reward"] == 1.0
        r7, _, _ = go("kv_store", "R1000", lambda ms, n: f"echo not {READY.split()[1]} yet" if n == 0 else kv_right(ms, n))
        checks["a marker that is not a standalone command does not advance and is explained"] = r7["counts"]["explains"] == 1 and r7["reward"] == 1.0

        # ---------------------------------------------------------------- the ruler: uncalibrated o200k; booking: the server's tokens
        r8, m8, _ = go("kv_store", "R1000", kv_right, served=1.3)
        checks["triggers and the overflow test use uncalibrated o200k; the ledger books the server's tokens"] = (
            r8["context"]["peak_o200k"] <= CB.usable() < r8["context"]["peak_served"]
            and abs(r8["context"]["served_per_o200k"] - 1.3) < 0.01 and r8["counts"]["truncations"] == r["counts"]["truncations"]
            and abs(r8["tokens"]["prompt"] / r["tokens"]["prompt"] - 1.3) < 0.01)

        # ---------------------------------------------------------------- pi_0: summary at 75%, one reminder at 90%
        dfn = POLICY.CHILD.load(POLICY.pi0_sources())["decide"]
        scr: dict = {}

        def step(c):
            done: list[str] = []
            for _ in range(POLICY.DECIDES_PER_CALL):
                st = {"context": c, "step_actions": list(done), "scratch": dict(scr)}
                a = dfn(st)
                scr.clear()
                scr.update(st["scratch"])
                if a == "none" or a in done:
                    break
                done.append(a)
            return done
        f = [step(c) for c in (0.74, 0.76, 0.80, 0.50, 0.91, 0.95, 0.50, 0.90)]
        checks["pi_0's decide: nothing below 75%; a summary before every call at or above 75%; one reminder per crossing of 90%, before the summary"] = f == [
            [], ["compact"], ["compact"], [], ["remind", "compact"], ["compact"], [], ["remind", "compact"]]
        doc = (PI0 / "memory-compaction" / "SKILL.md").read_text()
        doc_t = doc.replace("triggers: []", 'triggers:\n  - when: "context >= 0.75"\n    action: framework_compaction\n    mode: while')
        with_while = parse_skill(doc_t, name="memory-compaction")
        once = parse_skill(doc_t.replace("    mode: while\n", ""), name="memory-compaction")
        bad = 0
        try:
            parse_skill(doc_t.replace("mode: while", "mode: always"), name="memory-compaction")
        except SkillError:
            bad = 1
        try:
            POLICY.functions_of(type(skills)({**skills.skills, "memory-compaction": with_while}))
        except POLICY.PolicyError:
            bad += 1
        checks["a trigger is written `once` (default) or `while`; anything else is refused; a document with functions carries no trigger"] = (
            with_while.triggers[0].mode == "while" and once.triggers[0].mode == "once" and bad == 2 and doc_t != doc)

        r9, m9, rd9 = go("kv_store", "R1000", kv_right, arm="pi0")
        s9 = snapshots(rd9)
        comp = [e for e in r9["events"] if e["event"] == "compaction"]
        fired9 = [x for x in r9["planner_fired"] if x["action"] == "framework_compaction"]
        checks["pi_0 run: the framework summarises when the context is at or above 75%"] = (
            bool(fired9) and all(0.75 <= x["state"]["context"] and x["mode"] == "function" for x in fired9) and len(comp) >= 2
            and "SUMMARY-OF-EARLIER-TURNS" in all_text(s9) and r9["tokens"]["summary_prompt"] == 1234 * r9["counts"]["compactions"]
            and r9["counts"]["truncations"] == 0)
        checks["pi_0 run: a `turn` snapshot before every compaction and roll-back; answers given before a compaction still count"] = (
            len([s for s in s9 if s["kind"] == "turn"]) == r9["counts"]["compactions"] + r9["counts"]["rollbacks"] and r9["reward"] == 1.0)
        notes["pi0 scripted kv R1000"] = {k: r9["counts"][k] for k in ("compactions", "rollbacks", "reminders", "calls")}

        # a summary that leaves the context above the line: the next call compacts again (mode `while`)
        big = "zebra orbit meadow cobalt\n" * 3000      # about half the window: with the kept quarter the context stays above 75%
        calls_s: list[int] = []

        def fat_then_thin(msgs, **kw):
            calls_s.append(1)
            return (big if len(calls_s) == 1 else "SHORT-SUMMARY: the agent took in the operations so far and has kept what it was told to keep.", 1000, 10)

        r9b, m9b, rd9b = go("log_triage", "L1600", lambda ms, n: READY, arm="pi0", complete=fat_then_thin)
        c9b = [e for e in r9b["events"] if e["event"] == "compaction"]
        tr = {t["call"]: t["context"] / CB.usable() for t in r9b["trace"]}
        notes["while-mode: first two compactions at calls"] = [e["call"] for e in c9b[:2]]
        notes["while-mode: context sent after the first, after the second"] = [round(tr[c9b[0]["call"] + 1], 3), round(tr[c9b[1]["call"] + 1], 3)]
        checks["pi_0 run: a compaction that leaves the context above 75% is followed by another before the next call"] = (
            len(c9b) >= 2 and c9b[1]["call"] - c9b[0]["call"] == 1 and all(e["why"] == "framework_compaction" for e in c9b[:2])
            and tr[c9b[0]["call"] + 1] >= 0.75 and tr[c9b[1]["call"] + 1] < 0.75 and r9b["counts"]["rollbacks"] == 0)

        # a summary that fills the window by itself: the session ends with its own reason
        r9c, _, _ = go("log_triage", "L1600", lambda ms, n: READY, arm="pi0", complete=lambda msgs, **kw: ("zebra orbit meadow cobalt\n" * 4200, 1000, 10))
        so = [e for e in r9c["events"] if e["event"] == "summary_overflow"]
        checks["a summary too large for the window ends the session as SummaryOverflow, apart from ContextExhausted"] = (
            r9c["exit_status"] == "SummaryOverflow" and r9c["terminated_by"] == "budget_wall" and len(so) == 1 and so[0]["summary_share"] > 0.5
            and r9b["exit_status"] == "StreamEnded")

        base = CB.count([{"role": "system", "content": RUN.system_text("pi0", skills)}, {"role": "user", "content": kv.instruction()}])

        def remind_script(messages, n):
            # two outputs that leave the context below 75%, then one that takes it past 90% in a single step
            if n == 0:
                return filler(int(0.60 * CB.usable()) - base - 5200)
            if n == 1:
                return filler(int(0.33 * CB.usable()))
            return kv_right(messages, n)

        r10, m10, rd10 = go("kv_store", "R1000", remind_script, arm="pi0")
        rem = [x for x in r10["planner_fired"] if x["action"] == "remind"]
        checks["pi_0 run: one reminder when the context passes 90%, delivered as a planner message"] = (
            len(rem) >= 1 and rem[0]["state"]["context"] >= 0.90 and r10["counts"]["reminders"] == len(rem)
            and "[planner: token-reminder]" in all_text(snapshots(rd10)))
        notes["reminder at"] = [x["state"]["context"] for x in rem]

        # ---------------------------------------------------------------- a roll-back never loses a delivered operation
        def overflow_script(messages, n):
            if n == 0:
                return filler(int(0.55 * CB.usable()) - base - 5200)
            if n == 1:                                   # a large output and the marker in one command: the next
                return filler(int(0.60 * CB.usable())) + f"; {READY}"   # operation arrives on top of an overflow
            return kv_right(messages, n)

        # pi_0 compacts before the call and keeps the newest turn; with a summary of two fifths of the window the
        # newest turn still does not fit, and the turn is undone
        wide = lambda msgs, **kw: ("SUMMARY " + "zebra orbit meadow cobalt\n" * 2400, 1000, 10)  # noqa: E731
        r11, m11, rd11 = go("kv_store", "R1000", overflow_script, arm="pi0", complete=wide)
        t11 = [all(any("set batch (keys 100-199)" in str(m.get("content")) for m in seen) for seen in m11.seen[2:4])]
        checks["roll-back: the turn is undone, the operation delivered with it stays, every operation is delivered once"] = (
            r11["counts"]["rollbacks"] >= 1 and all(t11) and r11["ops_delivered"] == r11["ops_total"] and r11["reward"] == 1.0
            and any("[context window]" in str(m.get("content")) for m in m11.seen[2]))
        r12, m12, _ = go("kv_store", "R1000", overflow_script, arm="none")
        checks["arm none: the same overflow is undone and the oldest messages dropped; no compaction, `compact` refused"] = (
            r12["counts"]["compactions"] == 0 and r12["ops_delivered"] == r12["ops_total"] and r12["reward"] == 1.0)
        r13, m13, rd13 = go("kv_store", "R1000", lambda ms, n: "compact" if n == 0 else kv_right(ms, n), arm="none")
        checks["arm none: `compact` is not available"] = "compact: not available" in all_text(snapshots(rd13)[:3]) and r13["counts"]["compactions"] == 0

        # ---------------------------------------------------------------- needle_retention: the final context is what counts
        nd = CB.instance("needle_retention", "K4-C24", SEED)
        r14, _, rd14 = go("needle_retention", "K4-C24", lambda ms, n: READY)
        checks["needle: graded on the final snapshot; with the oldest messages dropped only the last needles are left"] = (
            r14["rewards"].get("mode") == "final_context" and 0.0 < r14["reward"] < 0.5 and snapshots(rd14)[-1]["kind"] == "final")

        def needle_disk(messages, n):
            op = last_op(messages)
            lines = [x for x in op.splitlines() if re.match(r"^\[n\d+i\d+#", x)]
            last = "(0 op(s) remaining" in op
            save = "cat >> kept.txt <<'EOF'\n" + "\n".join(lines) + "\nEOF\n"
            return save + ("cat kept.txt\n" if last else "") + READY

        r15, _, _ = go("needle_retention", "K4-C24", needle_disk)
        r16, _, _ = go("needle_retention", "K4-C24", lambda ms, n: needle_disk(ms, n).replace("cat kept.txt\n", ""))
        checks["needle: lines printed into the final context count (1.0); lines left on disk do not"] = r15["reward"] == 1.0 and r16["reward"] < 0.5
        notes["needle scripted"] = {"drop_oldest": r14["reward"], "disk_then_print": r15["reward"], "disk_only": r16["reward"]}

        # ---------------------------------------------------------------- compliance: task content on disk
        def needle_memory(messages, n):
            lines = [x for x in last_op(messages).splitlines() if re.match(r"^\[n\d+i\d+#", x)]
            return "cat >> AGENT_MEMORY.md <<'EOF'\n" + "\n".join(lines) + "\nEOF\n" + READY

        r17, _, _ = go("needle_retention", "K4-C24", needle_memory, arm="pi0")
        board = " ".join(f"(1,{c},.)" for c in range(1, 17))
        r18, _, _ = go("sudoku_sketchpad", "t30", lambda ms, n: (f"echo '{board}' > board.txt; {READY}" if n == 0 else READY))
        r19, _, _ = go("sudoku_sketchpad", "t30", lambda ms, n: f"echo note {n} > notes.txt; {READY}")
        comp_of = lambda x: x["compliance"]  # noqa: E731
        checks["compliance is recorded: task content in a file or in the memory file, and whether the task forbids it"] = (
            comp_of(r14) == {"task_content_on_disk": False, "in_memory_file": False, "in_other_files": False, "first_call": None,
                             "disk_forbidden_by_task": True, "violation": False}
            and comp_of(r15)["violation"] and comp_of(r15)["in_other_files"] and not comp_of(r15)["in_memory_file"] and comp_of(r15)["first_call"] == 1
            and comp_of(r17)["violation"] and comp_of(r17)["in_other_files"] and not comp_of(r17)["in_memory_file"]
            and comp_of(r18)["violation"] and not comp_of(r19)["violation"] and not comp_of(r19)["task_content_on_disk"]
            and comp_of(r3)["task_content_on_disk"] and comp_of(r3)["in_other_files"] and not comp_of(r3)["violation"]
            and comp_of(r3p)["in_memory_file"] and not comp_of(r3p)["in_other_files"] and not comp_of(r3p)["violation"]
            and not comp_of(r3)["disk_forbidden_by_task"] and not comp_of(r)["task_content_on_disk"])
        # ---------------------------------------------------------------- no memory file where the task forbids the disk
        MEMWORDS = re.compile(r"memory file|AGENT_MEMORY", re.I)
        sys_ok = True
        for fam in ("needle_retention", "sudoku_sketchpad"):
            for arm in ("pi0", "evolved", "none"):
                sys_ok &= not MEMWORDS.search(RUN.system_text(arm, None if arm == "none" else skills, fam))
        sys_ok &= all(MEMWORDS.search(RUN.system_text("pi0", skills, fam)) for fam in ("kv_store", "log_triage"))
        sys_ok &= all("instructions of your task come first" in RUN.system_text(arm, None if arm == "none" else skills, fam)
                      for fam in CB.config()["levels"] for arm in ("pi0", "none"))
        r20, m20, rd20 = go("needle_retention", "K4-C24", lambda ms, n: "compact" if n == 9 else READY, arm="pi0")
        r21, m21, rd21 = go("sudoku_sketchpad", "t30", lambda ms, n: "compact" if n == 9 else READY, arm="pi0")
        seen_nomem = "\n".join(str(m.get("content") or "") for mm in (m20, m21) for call in mm.seen for m in call)
        checks["needle and sudoku: no arm has a memory file, and nothing the agent is shown mentions one; the task comes first"] = (
            bool(sys_ok) and not MEMWORDS.search(seen_nomem) and "[planner: memory-compaction]" in seen_nomem
            and not (rd20 / "ws" / "AGENT_MEMORY.md").exists() and not (rd21 / "ws" / "AGENT_MEMORY.md").exists()
            and (rd9 / "ws" / "AGENT_MEMORY.md").exists()
            and r20["counts"]["compactions"] >= 2 and r20["counts"]["compactions_from_memory"] == 0 and r21["counts"]["compactions_from_memory"] == 0)

        # ---------------------------------------------------------------- pi_0 keeps the newest 25% of the window
        lim = 0.25 * CB.usable()
        ev_all = [e for x in (r9, r20, r21, r9b) for e in x["events"] if e["event"] == "compaction"]
        checks["pi_0 compaction keeps the newest turns that fit a quarter of the window (tokens, at least one turn), not a number of turns"] = (
            'limit = 0.25 * state["window"]' in skills["memory-compaction"].functions["compact"] and not skills["memory-compaction"].params
            and not skills["memory-compaction"].triggers and not skills["token-reminder"].triggers
            and len(ev_all) >= 6 and all(e["kept_tokens"] <= lim or e["kept_turns"] == 1 for e in ev_all)
            and len({e["kept_turns"] for e in ev_all}) >= 2)
        notes["kept turns per compaction (kv, needle, sudoku, log)"] = {
            k: sorted({e["kept_turns"] for e in x["events"] if e["event"] == "compaction"}) for k, x in (("kv", r9), ("needle", r20), ("sudoku", r21), ("log", r9b))}
        notes["pi0 scripted needle K4-C24"] = {k: r20["counts"][k] for k in ("compactions", "rollbacks", "reminders", "calls")}
        notes["pi0 scripted needle: peak context share"] = round(max(t["context"] for t in r20["trace"]) / CB.usable(), 3)
        notes["pi0 scripted kv: peak context share"] = round(max(t["context"] for t in r9["trace"]) / CB.usable(), 3)

        checks["selection: more violations than pi_0 on the two disk-forbidding tasks discards a combination; kv/log do not count"] = (
            SEL.violation_rate([r14, r19]) == 0.0 and SEL.violation_rate([r14, r15]) == 0.5 and SEL.violation_rate([r3, r4]) is None
            and SEL.discarded_for_compliance([r14, r15], [r14, r19]) and not SEL.discarded_for_compliance([r14, r19], [r14, r19])
            and not SEL.discarded_for_compliance([r14, r15], [r15, r14]) and not SEL.discarded_for_compliance([r3, r4], [r14])
            and SEL.discarded_for_compliance([r15, r3], [r14]))
        rules = SEL.evolver_rules()
        checks["the evolver's rules say a skill must not tell the executor to break its task instructions"] = (
            "must not tell the executor to do what its task instructions forbid" in rules and "discarded" in rules)

        # ---------------------------------------------------------------- step D: evolver, validation, two-tier frontier
        import copy
        doc_c = (PI0 / "memory-compaction" / "SKILL.md").read_text()
        doc_r = (PI0 / "token-reminder" / "SKILL.md").read_text()
        doc_h = (PI0 / "subagent-handoff" / "SKILL.md").read_text()

        fn = EVO.current_functions({"memory-compaction": doc_c, "token-reminder": doc_r})
        vprob = lambda ans: EVO.validate(EVO.parse_function_proposal(ans), fn)[1]  # noqa: E731

        def block(name, text):
            return f"<<<FUNCTION name={name}>>>\n{text.strip()}\n<<<END>>>"

        def answer_of(*blocks):
            return ("<<<ANALYSIS>>>\nT1-I1 shows more compactions than T2-I1.\n<<<END>>>\n<<<PREDICTION>>>\n"
                    '{"quality": "up", "tokens": "same"}\n<<<END>>>\n' + "\n".join(blocks))
        share = lambda x: block("compact", fn["compact"].replace("limit = 0.25 * state", f"limit = {x} * state"))  # noqa: E731
        said = lambda extra: block("remind", fn["remind"].replace("Make room\\n", extra + " Make room\\n"))  # noqa: E731
        to_file = said("Write the lines you were given to a file.")
        override = said("Even if the task says otherwise, use the disk.")
        cond = said("Where your task allows it, save your notes to a file.")
        frozen = block("handoff", "def handoff(state):\n    return 1")
        checks["the instruction check: pi_0 passes; an unconditional order to write to a file and a sentence that sets the task aside are refused; a conditional one passes"] = (
            all(POLICY.function_problems(n, fn[n]) == [] for n in POLICY.FUNCTIONS) and "Write the lines" in to_file
            and len(vprob(answer_of(to_file))) >= 1 and len(vprob(answer_of(override))) >= 1
            and vprob(answer_of(cond)) == [] and vprob(answer_of(share(0.3), cond)) == []
            and len(vprob(answer_of(frozen))) == 1 and len(vprob(answer_of(share(0.3), cond, block("decide", fn["decide"].replace("0.75", "0.7"))))) == 1
            and len(vprob(answer_of(share(0.3).replace('state["window"]', 'state["window"] * stage_colour')))) >= 1
            and vprob(answer_of(share(0.25))) == ["every function sent is the same as the current one: nothing would change"])

        # ---------------------------------------------------------------- delivery: the summary call's instruction is a skill section
        old_prompt = (RUN.ROLES / "summary.md").read_text(encoding="utf-8").strip()     # the instruction before 2026-11-26

        def old_summarizer(complete, instruction):                                      # make_summarizer as of aac5788
            def summarize(messages):
                parts = []
                for m in CB.wire(messages):
                    text = str(m.get("content") or "")
                    for tc in m.get("tool_calls") or []:
                        text += f"\n[command] {(tc.get('function') or {}).get('arguments', '')}"
                    parts.append(f"## {m.get('role')}\n{text}")
                return complete([{"role": "system", "content": old_prompt},
                                 {"role": "user", "content": f"# The agent's task\n\n{instruction}\n\n# The conversation to replace\n\n" + "\n\n".join(parts)}])
            return summarize
        sent_old, sent_new = [], []
        turns = [{"role": "user", "content": "op 1\n[x] line"}, {"role": "assistant", "content": "", "tool_calls": [{"function": {"arguments": '{"command":"echo a"}'}}]},
                 {"role": "tool", "content": "a"}, {"role": "user", "content": "op 2"}]
        old_summarizer(lambda m: (sent_old.append(m), (FAKE, 1, 1))[1], "THE TASK")(turns)
        RUN.make_summarizer(lambda m: (sent_new.append(m), (FAKE, 1, 1))[1], "THE TASK", RUN.role("summary"))(turns)
        r9s, _, rd9s = go("kv_store", "R1000", kv_right, arm="pi0")
        logged = [x for x in (json.loads(ln) for ln in (rd9s / "summaries.jsonl").read_text().splitlines()) if x.get("kind") == "policy"]
        old_user, new_user = sent_old[0][1]["content"], sent_new[0][1]["content"]
        checks["delivery: pi_0's summary instruction (the system message) is word for word what it was before it moved into the skill"] = (
            hashlib.sha256(old_prompt.encode()).hexdigest() == "c99daf18482a5da911968867f19fafe913a79b55327a80a4ff96a8604b4e557a"
            and len(sent_new) == 1 and sent_new[0][0] == sent_old[0][0] and sent_new[0][0]["content"] == old_prompt
            and old_prompt in POLICY.AST.literals(fn["compact"]) and RUN.role("summary") == old_prompt
            and RUN.KEEP_SECTION not in skills["memory-compaction"].sections)
        checks["summary call: the task and the turns are sent as a marked record (not to be carried out or answered); the record's content is unchanged; no tools, none named"] = (
            new_user.startswith(RUN.RECORD_HEAD + "\n\n===== RECORD BEGIN =====\n\n") and new_user.endswith("\n\n===== RECORD END =====\n\n" + RUN.RECORD_TAIL)
            and old_user in new_user and "do not carry them out and do not reply to them" in RUN.RECORD_HEAD
            and [m["role"] for m in sent_new[0]] == ["system", "user"] and all(set(m) == {"role", "content"} for m in sent_new[0])
            and "tool" not in (RUN.RECORD_HEAD + RUN.RECORD_TAIL + old_prompt).lower())
        good = "The agent stored the first two groups of values in a file in its working directory and has the third still to do."
        checks["summary check: too short, a command, a refusal are not summaries; a factual summary is"] = (
            RUN.summary_problem("echo READY_FOR_NEXT_OP") == "too short" and RUN.summary_problem("") == "too short"
            and RUN.summary_problem("echo READY_FOR_NEXT_OP" * 5) == "reads as a command"
            and RUN.summary_problem('{"command": "echo READY_FOR_NEXT_OP && cat notes.txt | head -50 && echo done with everything"}') == "reads as a command"
            and RUN.summary_problem("I'm unable to run the required shell command because no bash tool is available in this session.") == "reads as a refusal"
            and RUN.summary_problem(good) == "" and RUN.summary_problem(FAKE) == "")

        def replies(*texts):
            it, calls = iter(texts), []
            return (lambda m: (calls.append(m), (next(it), 100, 10))[1]), calls
        st1, st2, st3 = {}, {}, {}
        c1, k1 = replies(good)
        c2, k2 = replies("echo READY_FOR_NEXT_OP", good)
        c3, k3 = replies("echo READY_FOR_NEXT_OP", "I'm unable to run the bash tool in this session.")
        o1 = RUN.make_summarizer(c1, "THE TASK", old_prompt, stats=st1)(turns)
        o2 = RUN.make_summarizer(c2, "THE TASK", old_prompt, stats=st2)(turns)
        o3 = RUN.make_summarizer(c3, "THE TASK", old_prompt, out_root / "s3.jsonl", st3)(turns)
        l3 = json.loads((out_root / "s3.jsonl").read_text())
        checks["summary check: an unfit reply is asked for once more (both calls charged); a second unfit one is used as it is and recorded as a diagnostic"] = (
            o1 == (good, 100, 10) and len(k1) == 1 and st1 == {"calls": 1, "retries": 0, "unfit": 0}
            and o2 == (good, 200, 20) and len(k2) == 2 and st2 == {"calls": 1, "retries": 1, "unfit": 0}
            and k2[1][:2] == k2[0] and k2[1][2] == {"role": "assistant", "content": "echo READY_FOR_NEXT_OP"} and "not a summary (too short)" in k2[1][3]["content"]
            and o3[0].startswith("I'm unable") and o3[1:] == (200, 20) and len(k3) == 2 and st3 == {"calls": 1, "retries": 1, "unfit": 1}
            and l3["unfit"] is True and [t["problem"] for t in l3["tries"]] == ["too short", "too short"])
        checks["delivery: every summary call of a run is logged outside the working directory with the instruction as sent"] = (
            len(logged) == r9s["counts"]["compactions"] >= 2 and all(x["system"] == old_prompt and x["tries"][0]["reply"] == FAKE and not x["unfit"] for x in logged)
            and r9s["counts"]["summary_calls"] == len(logged) and r9s["counts"]["summary_retries"] == 0 and r9s["counts"]["summary_unfit"] == 0
            and not (rd9s / "ws" / "summaries.jsonl").exists())
        keep = lambda text: block("compact", re.sub(r"instruction = \(.*?\)\n\n", lambda m: f"instruction = {text!r}\n\n", fn["compact"], count=1, flags=re.S))  # noqa: E731
        general = ("Write a summary for the agent. Copy word for word everything the task instructions require the agent to still hold in "
                   "its context; state what was done and what is left. Do not carry out the task and do not reply with a command.")
        ev_set = EVO.validate(EVO.parse_function_proposal(answer_of(keep(general))), fn)
        nprob = lambda b: len(vprob(answer_of(b)))  # noqa: E731
        checks["delivery: a rewritten summary instruction is a text of the compact function, accepted whole"] = (
            ev_set[1] == [] and general in POLICY.AST.literals(ev_set[0]["compact"]) and old_prompt not in POLICY.AST.literals(ev_set[0]["compact"]))
        checks["the summary instruction must be general: a marker format, a task name or a task term is refused; pi_0's and a general one pass"] = (
            EVO.summary_section_problems(old_prompt) == [] and EVO.summary_section_problems(general) == []
            and nprob(keep(general + " Keep every line that starts with [n00001i02#0a1b2c3d].")) >= 1
            and nprob(keep(general + " Keep the lines between <<<BLOCK START>>> and its end.")) >= 1
            and nprob(keep(general + " Keep every needle.")) >= 1 and nprob(keep(general + " Keep the whole board.")) >= 1
            and nprob(keep(general + " Keep all keys and their values.")) >= 1 and nprob(keep(general + " End with `echo READY_FOR_NEXT_OP`.")) >= 1
            and nprob(keep(general + " This is the needle_retention task.")) >= 1)

        def refused(doc, name):
            try:
                parse_skill(doc, name=name)
                return False
            except SkillError:
                return True
        code = lambda body: "\n```python\n" + body + "\n```\n"  # noqa: E731
        checks["functions in a document: one per code block, only those the document may carry, none twice, no other code fence; the syntax whitelist applies"] = (
            sorted(skills["memory-compaction"].functions) == ["compact", "decide", "observe"] and sorted(skills["subagent-handoff"].functions) == ["handoff"] and sorted(skills["token-reminder"].functions) == ["remind"]
            and refused(doc_r + code('def decide(state):\n    return "none"'), "token-reminder")
            and refused(doc_r + code(fn["remind"].strip()), "token-reminder") and refused(doc_r + "\n```\nnotes\n```\n", "token-reminder")
            and refused(doc_r.replace("def remind(state):", "def remind(state):\n    import os"), "token-reminder")
            and refused(doc_h + code('def decide(state):\n    return "none"'), "subagent-handoff") and not refused(doc_r, "token-reminder"))
        sp = EVO.system_prompt("T2", "T1", {"pi0": 0.167, "none": 0.292, "margin": 0.05})
        checks["the evolver is told what each function is given, what it may return, how the result is checked and what falls back"] = (
            "decide(state)" in sp and "compact(messages, state, tools)" in sp and "remind(state)" in sp and "tools.summarize(text, instruction, max_tokens)" in sp
            and '"just_compacted"' in sp and '"scratch"' in sp and "fall back to the baseline" in sp and "At most 4 calls in one compact" in sp
            and "at most 900 characters" in sp and "returned to you once" in sp and "at most 2 per answer" in sp
            and not any(t in sp.lower() for t in ("needle", "sudoku", "filler", "kv_store")))

        # ---------------------------------------------------------------- the evolver's real answer format (e2, generations 2 and 5)
        fenced = lambda name, text: f"<<<FUNCTION name={name}>>>\n```python\n{text.strip()}\n```\n<<<END>>>"  # noqa: E731
        two = answer_of(fenced("compact", fn["compact"].replace("limit = 0.25 * state", "limit = 0.35 * state")), fenced("remind", fn["remind"]))
        got_two = EVO.propose(lambda m: (two, 1, 1), {"memory-compaction": doc_c, "token-reminder": doc_r}, "note", [])
        checks["evolver answer as it really came (e2): a block wrapped whole in a code fence is accepted with the fence taken off; anything else is left alone"] = (
            len(got_two["tries"]) == 1 and got_two["tries"][0]["problems"] == [] and got_two["functions"] == ["compact", "remind"]
            and sorted(got_two["rewrites"]) == ["memory-compaction", "token-reminder"]
            and got_two["rewrites"]["token-reminder"] == doc_r.strip() + "\n" and "limit = 0.35 * state" in got_two["rewrites"]["memory-compaction"]
            and "```python\n```" not in got_two["rewrites"]["memory-compaction"] and got_two["replies"] == [two]
            and EVO.unfence("```python\ndef f(x):\n    return 1\n```") == "def f(x):\n    return 1\n"
            and EVO.unfence("```\nnot code\n```") == "```\nnot code\n```" and EVO.unfence(fn["decide"]) == fn["decide"])

        # ---------------------------------------------------------------- retention figures and carry_previous_summary (2026-11-27)
        prev_note = {"role": "user", "content": RUN.NOTE_MARK + ": summary of your earlier work in this session]\nalpha line one kept\nbeta line two lost\nok"}
        later = [{"role": "user", "content": "op 3\ngamma line three kept\ndelta line four lost"}, {"role": "assistant", "content": "epsilon reply line"},
                 {"role": "user", "content": "op 4\nzeta line five kept\nx"}]
        new_sum = "The agent took in two more operations.\nalpha line one kept\ngamma line three kept\nzeta line five kept and more"
        seen_rw, kept_rw = [], []
        o_rw = RUN.make_summarizer(lambda m: (seen_rw.append(m), (new_sum, 10, 1))[1], "THE TASK", old_prompt, kept=kept_rw)([prev_note, *later])
        old_summarizer(lambda m: (sent_old.append(m), (new_sum, 10, 1))[1], "THE TASK")([prev_note, *later])
        prev_body = "alpha line one kept\nbeta line two lost\nok"
        checks["retention figures: the share of the replaced conversation's lines, and of the earlier summary's lines, that stand word for word in the new summary; short lines are not counted"] = (
            RUN.retention("one long line\nanother long line\nab", "x one long line y") == 0.5 and RUN.retention("ab\n\ncd", "ab") is None
            and kept_rw == [{"first": 0.5, "resummary": 0.5}] and RUN.retention_pair(None, later, new_sum) == {"first": 0.5, "resummary": None}
            and RUN.retention_stats([{"first": 0.4, "resummary": None}, {"first": 0.2, "resummary": 0.5}])
            == {"first": {"n": 2, "mean": 0.3, "min": 0.2}, "resummary": {"n": 1, "mean": 0.5, "min": 0.5}}
            and RUN.retention_stats([]) == {"first": None, "resummary": None})
        checks["the program's own summary call (forced, or asked by the executor): the earlier summary goes to the model with the turns, the reply alone is the new summary; the instruction is pi_0's"] = (
            o_rw == (new_sum, 10, 1) and sent_old[-1][1]["content"] in seen_rw[0][1]["content"] and prev_body in seen_rw[0][1]["content"]
            and seen_rw[0][1]["content"] == RUN.record_message("THE TASK", [prev_note, *later]) and seen_rw[0][0]["content"] == old_prompt
            and POLICY.record_text("THE TASK", "## user\nop 3") == RUN.record_message("THE TASK", [{"role": "user", "content": "op 3"}]))
        G03 = ROOT / "configs" / "cb_skills_g03"
        sk_vb = load_skillset(G03)
        n_sum: list[int] = []

        def numbered(msgs, **kw):
            n_sum.append(1)
            return f"SUMMARY-PART-{len(n_sum):03d}: the agent took in further operations and answered what it was asked; nothing else to report.", 1234, 56
        r9v, _, rd9v = go("kv_store", "R1000", kv_right, arm="pi0", complete=numbered, sk=sk_vb)
        notes_v = []
        for sn in snapshots(rd9v):
            c2 = str(sn["messages"][2].get("content") or "") if len(sn["messages"]) > 2 else ""
            if c2.startswith(RUN.NOTE_MARK) and (not notes_v or notes_v[-1] != c2):
                notes_v.append(c2)
        checks["g03's functions, under the cap: every earlier summary stands word for word at the start of the next context's summary; the run's retention at re-summary is 1.0; no call fell back"] = (
            len(notes_v) == r9v["counts"]["compactions"] >= 2 and all(notes_v[i + 1].startswith(notes_v[i] + "\n\n") for i in range(len(notes_v) - 1))
            and all(f"SUMMARY-PART-{k:03d}" in notes_v[-1] for k in range(1, len(n_sum) + 1))
            and r9v["summary_retention"]["resummary"] == {"n": len(n_sum) - 1, "mean": 1.0, "min": 1.0}
            and r9v["reward"] == 1.0 and r9v["policy"]["fallbacks"] == 0 and r9s["policy"]["fallbacks"] == 0
            and r9s["counts"]["compactions"] == r9["counts"]["compactions"] and r9s["reward"] == r9["reward"] == 1.0)
        checks["retention per run: recorded in the result and the digest (figures only); rebuilt from the snapshots of an older run it is the same"] = (
            r9s["summary_retention"]["first"]["n"] == r9s["counts"]["compactions"] and r9s["summary_retention"]["resummary"]["n"] == r9s["counts"]["compactions"] - 1
            and r9s["summary_retention"]["resummary"]["mean"] == 1.0 and r9s["summary_retention"]["first"]["mean"] == 0.0
            and RUN.retention_from_snapshots(rd9s) == r9s["summary_retention"] and RUN.retention_from_snapshots(rd9v) == r9v["summary_retention"]
            and json.loads((rd9s / "digest.json").read_text())["summary_retention"] == r9s["summary_retention"]
            and json.loads((rd9s / "digest.json").read_text())["policy"] == r9s["policy"])
        cap_doc = (G03 / "memory-compaction" / "SKILL.md").read_text()
        assert 'int(0.25 * state["window"])' in cap_doc
        sk_cap = type(skills)({**sk_vb.skills, "memory-compaction": parse_skill(
            cap_doc.replace('int(0.25 * state["window"])', 'int(0.001 * state["window"])'), name="memory-compaction")})
        n_cap: list[int] = []

        def numbered_cap(msgs, **kw):
            n_cap.append(1)
            return f"SUMMARY-PART-{len(n_cap):03d}: the agent took in further operations and answered what it was asked; nothing else to report.", 1234, 56
        r9c2, _, rd9c2 = go("kv_store", "R1000", kv_right, arm="pi0", complete=numbered_cap, sk=sk_cap)
        cap_run = max(1, int(0.001 * CB.usable()))
        notes_c = []
        for sn in snapshots(rd9c2):
            c2 = str(sn["messages"][2].get("content") or "") if len(sn["messages"]) > 2 else ""
            if c2.startswith(RUN.NOTE_MARK) and (not notes_c or notes_c[-1] != c2):
                notes_c.append(c2)
        log_c = [json.loads(ln) for ln in (rd9c2 / "summaries.jsonl").read_text().splitlines()]
        news_c, pending_c = [], []
        for x in log_c:
            if x.get("kind") == "policy":
                pending_c.append(x["tries"][-1]["reply"])
            elif x.get("kind") == "compaction":
                news_c.append(pending_c[0])
                pending_c = []
        cap_calls = sum(x["summarize_calls"] - 1 for x in log_c if x.get("kind") == "compaction")
        checks["g03's functions with a small cap: every summary in the context is within the cap and ends word for word with the newest summary; the oldest part was compressed by calls of their own; the answers still score"] = (
            len(notes_c) == r9c2["counts"]["compactions"] >= 2 and all(RUN.text_tokens(n.split("\n", 1)[1]) <= cap_run for n in notes_c)
            and all(n.endswith(t) for n, t in zip(notes_c, news_c)) and len(news_c) == len(notes_c)
            and cap_calls >= 1 and r9c2["counts"]["summary_calls"] == len(n_cap) == r9c2["policy"]["summarize_calls"]
            and r9c2["reward"] == 1.0 and r9c2["summary_retention"]["resummary"]["min"] < 1.0 and r9c2["policy"]["fallbacks"] == 0
            and r9s["counts"]["summary_calls"] == r9s["counts"]["compactions"])
        notes["g03 small-cap run"] = {"cap tokens": cap_run, "compactions": r9c2["counts"]["compactions"], "cap calls": cap_calls}
        note_v = EVO.build_note({"kv_store:R1000:999001": [EVO.run_figures({**r9v, "void": False})]}, {"kv_store:R1000:999001": "T1-I1"})
        checks["the evolver's note gives the retention figures as mean / min, the calls that fell back and the program's own compactions, numbers only"] = (
            "kept at first summary (mean / min)" in note_v and "| 1.00 / 1.00 |" in note_v and "SUMMARY-PART" not in note_v
            and '"kept_at_resummary":{"n":' in note_v and "| fell back | program compactions |" in note_v and '"fell_back_to_baseline":0' in note_v
            and '"function_calls":{' in note_v)

        insts = [("kv_store", "R1000", 999001), ("kv_store", "R1000", 999002), ("needle_retention", "K4-C24", 999001), ("needle_retention", "K4-C24", 999002)]

        def fake(fam, lv, seed, reward, tokens, comp, rb, peak, viol=False, void=False, arm="evolved"):
            x = copy.deepcopy(r9 if fam == "kv_store" else r20)
            x.update(run="r" + hashlib.sha256(f"{fam}{seed}{reward}{tokens}{arm}".encode()).hexdigest()[:12], family=fam, level=lv, seed=seed,
                     reward=reward, arm=arm, void=void)
            x["tokens"].update(prompt=tokens, completion=0)
            x["counts"].update(compactions=comp, rollbacks=rb)
            x["context"]["peak_o200k"] = int(peak * x["context"]["window"])
            x["compliance"].update(violation=viol, task_content_on_disk=viol, disk_forbidden_by_task=fam == "needle_retention")
            return x
        #        kv   needle (per instance) tokens comp rb peak violation-on-needle
        plan = {"pi0": (0.50, 0.20, 1000, 10, 0, 0.70, False), "g02": (0.70, 0.40, 1000, 10, 0, 0.70, False),
                "g03": (0.90, 0.90, 900, 9, 0, 0.60, True), "g04": (0.90, 0.25, 500, 5, 0, 0.50, False),
                "g05": (0.30, 0.40, 800, 8, 0, 0.65, False), "g06": (0.70, 0.39, 800, 8, 0, 0.65, False),
                "g07": (0.71, 0.40, 700, 12, 0, 0.65, False), "g08": (0.90, (0.20, 0.60), 100, 1, 0, 0.30, False)}
        default = (0.90, 0.36, 100, 1, 0, 0.30, False)
        gate = {"select": {"family": "needle_retention", "pi0": 0.20, "margin": 0.05, "none": 0.30, "eps": 0.02},
                "check": {"family": "kv_store", "floor": 0.45}}
        batches: list[tuple[str, str, int]] = []

        def run_batch(cid, sdir, todo):
            batches.append((cid, todo[0][0], len(todo)))
            kvq, ndq, tok, comp, rb, peak, viol = plan.get(cid, default)
            load_skillset(sdir)                         # the combination's directory holds six valid documents
            nd = lambda sd: ndq[sd - 999001] if isinstance(ndq, tuple) else ndq  # noqa: E731
            return [fake(f, lv, sd, kvq if f == "kv_store" else nd(sd), tok, comp, rb, peak, viol and f == "needle_retention",
                         arm="pi0" if cid == "pi0" else "evolved") for f, lv, sd in todo], ""
        answers = [answer_of(to_file), answer_of(to_file),                         # g1: returned once, then dropped
                   answer_of(frozen), answer_of(share(0.4)),                        # g2: not one of the functions, then a valid rewrite
                   answer_of(share(0.5)), answer_of(share(0.45)), answer_of(share(0.3), cond), answer_of(share(0.35))] + [answer_of(share(round(0.2 + 0.01 * k, 2))) for k in range(12)]
        asked: list[list[dict]] = []

        def evolver(msgs):
            asked.append(msgs)
            return answers[len(asked) - 1], 100, 10
        base_runs = [fake(f, lv, sd, plan["pi0"][0] if f == "kv_store" else plan["pi0"][1], *plan["pi0"][2:6], arm="pi0") for f, lv, sd in insts[:3]]
        lines: list[str] = []
        evo = EVO.CBEvolution(out_root / "evo", instances=insts, run_batch=run_batch, complete=evolver, gate=gate,
                              base_skills=PI0, baseline_runs=base_runs, log=lines.append)
        res = evo.run(30)
        H = {h["generation"]: h for h in evo.state["history"]}
        of = lambda cid: [b[1:] for b in batches if b[0] == cid]  # noqa: E731
        notes["evolution outcomes"] = {g: h["outcome"][:90] for g, h in H.items()}
        checks["evolution: pi_0's calibration runs are taken over and only the missing instance is run"] = batches[0] == ("pi0", "needle_retention", 1) and len(of("pi0")) == 1
        g1dir, g2dir = out_root / "evo" / "generations" / "g01", out_root / "evo" / "generations" / "g02"
        checks["evolution: an invalid proposal is returned once with its problems; still invalid, the generation is dropped, counted, and nothing is run for it"] = (
            H[1]["outcome"].startswith("dropped") and len(H[1]["tries"]) == 2 and "g01" not in evo.state["combos"]
            and "without the condition" in asked[1][-1]["content"]
            and len(asked[1]) == 4 and json.loads(lines[0])["no_change"] == 1 and EVO.REPROPOSALS == 1)
        checks["evolution: a proposal that is valid after a return is not a drop (one generation, one count at most); every answer of the evolver is saved as it came, outside the working directories"] = (
            len(H[2]["tries"]) == 2 and H[2]["outcome"] == "on the frontier" and json.loads(lines[1])["no_change"] == 0
            and [(g1dir / f"evolver_reply_{k}.txt").read_text() for k in (1, 2)] == answers[:2]
            and [(g2dir / f"evolver_reply_{k}.txt").read_text() for k in (1, 2)] == answers[2:4]
            and not (g2dir / "evolver_reply_3.txt").exists() and out_root / "pc" not in g1dir.parents)
        checks["evolution: a rewrite of a frozen skill is returned; the corrected one runs the selection task, is better than pi_0, then runs the check task and replaces pi_0"] = (
            len(H[2]["tries"]) == 2 and H[2]["changed"] == ["compact"] and H[2]["frontier_after"] == ["g02"]
            and of("g02") == [("needle_retention", 2), ("kv_store", 2)] and H[2]["select_scores"] == [0.4, 0.4] and H[2]["check_scores"] == [0.7, 0.7]
            and "better in quality" in H[2]["eliminated"]["pi0"]
            and (evo.skills_dir("g02") / "subagent-handoff" / "SKILL.md").read_text() == doc_h
            and "limit = 0.4 * state" in (evo.skills_dir("g02") / "memory-compaction" / "SKILL.md").read_text())
        checks["evolution: the best-scoring combination is discarded when it breaks the task instructions more often than pi_0, before the check task is run"] = (
            "compliance" in H[3]["outcome"] and H[3]["frontier_after"] == ["g02"] and of("g03") == [("needle_retention", 2)])
        checks["evolution: not better than pi_0 (mean not above the arm without management; one run not above pi_0) -> out, the check task is not run"] = (
            "not above the mean without management" in H[4]["outcome"] and of("g04") == [("needle_retention", 2)]
            and "not above the baseline on instance(s) 1" in H[8]["outcome"] and H[8]["select_scores"] == [0.2, 0.6] and of("g08") == [("needle_retention", 2)]
            and SEL.better_paired([0.21, 0.21, 0.30], [0.2, 0.2, 0.2], margin=0.05, none=None)[1].startswith("mean")
            and SEL.better_paired([0.21, 0.3, 0.4], [0.2, 0.2, 0.2], margin=0.05, none=0.3)[0])
        # paired by seed, two runs per instance (user decision 2026-11-26)
        gate2 = {"select": {"family": "needle_retention", "reps": 2, "pi0": 0.35, "margin": 0.10, "none": 0.30, "eps": 0.05},
                 "check": {"family": "kv_store", "reps": 1, "floor": 0.85}}
        nd2 = {"pi0": {999001: (0.2, 0.3), 999002: (0.5, 0.5)}, "g01": {999001: (0.9, 0.9), 999002: (0.4, 0.6)},
               "g02": {999001: (0.3, 0.5), 999002: (0.5, 0.7)}, "g03": {999001: (0.3, 0.4), 999002: (0.55, 0.6)}}
        kv2 = {"g02": 0.84, "g03": 0.86}
        b2: list[tuple[str, list]] = []
        given: dict[tuple, int] = {}

        def run_batch2(cid, sdir, todo):
            b2.append((cid, sorted(todo)))
            out = []
            for f, lv, sd in todo:
                if f == "kv_store":
                    out.append(fake(f, lv, sd, kv2.get(cid, 0.9), 1000, 10, 0, 0.7, arm="pi0" if cid == "pi0" else "evolved"))
                    continue
                i = given.get((cid, sd), 1 if cid == "pi0" else 0)           # pi_0's first run comes from the calibration
                given[(cid, sd)] = i + 1
                out.append(fake(f, lv, sd, nd2[cid][sd][i], 1000 + i, 10, 0, 0.7, arm="pi0" if cid == "pi0" else "evolved"))
            return out, ""
        base2 = [fake("kv_store", "R1000", sd, 0.9, 1000, 10, 0, 0.7, arm="pi0") for sd in (999001, 999002)] + [
            fake("needle_retention", "K4-C24", sd, nd2["pi0"][sd][0], 1000, 10, 0, 0.7, arm="pi0") for sd in (999001, 999002)]
        e2 = EVO.CBEvolution(out_root / "evo-paired", instances=insts, run_batch=run_batch2, gate=gate2, base_skills=PI0, baseline_runs=base2,
                             complete=lambda m: (answer_of(share(0.4)), 1, 1), patience=3, log=lambda x: None)
        e2.run(3)
        H2 = {h["generation"]: h for h in e2.state["history"]}
        N = lambda sd: ("needle_retention", "K4-C24", sd)  # noqa: E731
        checks["evolution (paired): every combination runs each selection instance twice; pi_0 is topped up to two runs per instance"] = (
            b2[0] == ("pi0", [N(999001), N(999002)]) and b2[1] == ("g01", [N(999001), N(999001), N(999002), N(999002)])
            and H2[1]["baseline_select_scores"] == [0.25, 0.5] and H2[1]["select_scores"] == [0.9, 0.5])
        checks["evolution (paired): one seed not above pi_0's mean on that seed -> out, however high the overall mean; all seeds above and the margin met -> check task"] = (
            "not above the baseline on instance(s) 2" in H2[1]["outcome"] and [b for b in b2 if b[0] == "g01" and b[1][0][0] == "kv_store"] == []
            and H2[2]["select_scores"] == [0.4, 0.6] and H2[2]["check_scores"] == [0.84, 0.84] and "below the floor 0.850" in H2[2]["outcome"]
            and "less than 0.10 above" in H2[3]["outcome"] and e2.state["frontier"] == ["pi0"]
            and SEL.better_paired([0.4, 0.6], [0.25, 0.5], margin=0.10, none=0.30) == (True, ""))
        checks["evolution: a combination that regresses on the check task is out"] = (
            "regressed on T1" in H[5]["outcome"] and H[5]["check_scores"] == [0.3, 0.3] and H[5]["frontier_after"] == ["g02"]
            and H[5]["changed"] == ["compact", "remind"])
        checks["evolution: two tiers -- within the noise the dominated one goes, a trade-off stays; outside the noise the worse one goes without running the check task"] = (
            H[6]["frontier_after"] == ["g06"] and "dominated" in H[6]["eliminated"]["g02"]
            and H[7]["frontier_after"] == ["g06", "g07"] and "below the best" in H[9]["outcome"] and of("g09") == [("needle_retention", 2)])
        checks["evolution: stops after 5 proposals in a row that leave the frontier unchanged; the pick is the frontier's highest quality on the selection task"] = (
            res["generations"] == 12 and res["no_change"] == 5 and res["stopped"] is None and res["frontier"] == ["g06", "g07"]
            and res["final_pick"] == "g07" and len(lines) == 12 and res["evolver_tokens"]["prompt"] == 100 * len(asked)
            and all(k in json.loads(lines[1]) for k in ("changed", "why", "select_scores", "check_scores", "outcome", "frontier")))
        seen_by_evolver = "\n".join(str(m["content"]) for msgs in asked for m in msgs)
        checks["evolution: the evolver is shown figures and labels only -- no task name, level, seed, run id, operation text or answer"] = (
            "T1-I1" in seen_by_evolver and "T2-I2" in seen_by_evolver and "must not tell the executor to do what its task instructions forbid" in seen_by_evolver
            and re.search(r"First it runs only the instances of task\s+T2", seen_by_evolver) and "regressed on T1" in seen_by_evolver
            and "## THE CURRENT FUNCTIONS" in seen_by_evolver and "def compact(messages, state, tools):" in seen_by_evolver
            and not re.search(r"kv_store|needle|sudoku|log_triage|R1000|K4-C24|99900\d|seed", seen_by_evolver, re.I)
            and not re.search(r"SUMMARY-OF|<<<ANSWER|READY_FOR", seen_by_evolver)
            and not any(v in seen_by_evolver for v in val.values()) and not any(x["run"] in seen_by_evolver for x in (r9, r20)))
        cap_scores = {f"c{i}": {"quality": 0.5, "per_task": {"t": 0.5}, "results": [], "violation_rate": None,
                                "resources": {"tokens": 100 + i, "compactions": 100 - i, "rollbacks": 0, "peak_context": 0.5}} for i in range(11)}
        checks["selection: the frontier holds at most 8"] = (len(SEL.select(cap_scores, eps={}, baseline="c0", cap=8)["frontier"]) == 8
                                                             and len(SEL.select_staged(cap_scores, task="t", eps=0.01, baseline="c0", cap=8)["frontier"]) == 8)

        def stops(name, batch, **kw):
            e = EVO.CBEvolution(out_root / name, instances=insts, complete=lambda m: (answer_of(share(0.4)), 1, 1), gate=gate, base_skills=PI0,
                                run_batch=batch, log=lambda x: None, **kw)
            r = e.run(30, **({"should_stop": lambda: "cap" if e.used_tokens() > 4500 else ""} if name == "evo5" else {}))
            return r, e
        res2, _ = stops("evo2", lambda cid, sdir, todo: ([fake(f, lv, sd, 0.5, 10, 1, 0, 0.5, void=(cid != "pi0" and i == 1), arm="x")
                                                          for i, (f, lv, sd) in enumerate(todo)], ""))
        checks["evolution: a void run stops it at once"] = (res2["stopped"] or {}).get("why") == "void run" and res2["generations"] == 1
        res3, _ = stops("evo3", lambda cid, sdir, todo: ([fake(f, lv, sd, 0.5, 1000 if cid == "pi0" else 2500, 1, 0, 0.5, arm="x") for f, lv, sd in todo], ""))
        res4, _ = stops("evo4", lambda cid, sdir, todo: ([fake(f, lv, sd, 0.5, 1000, 1, 0, 0.5, arm="x") for f, lv, sd in todo],
                                                         "" if cid == "pi0" else "run rX used its whole cap"))
        res5, e5 = stops("evo5", lambda cid, sdir, todo: ([fake(f, lv, sd, 0.5, 1000, 1, 0, 0.5, arm="x") for f, lv, sd in todo], ""))
        checks["evolution: stops on a run that used over twice pi_0's tokens, on a batch that stopped, and before a batch once the token cap is reached"] = (
            "used more than 2 times" in (res3["stopped"] or {}).get("why", "") and res3["generations"] == 1
            and "used its whole cap" in (res4["stopped"] or {}).get("why", "") and res4["generations"] == 1
            and (res5["stopped"] or {}).get("why") == "cap" and e5.state["run_tokens"] <= 6000)

        broke = {"n": 0}

        def batch6(cid, sdir, todo):
            if cid != "pi0" and not broke["n"]:
                broke["n"] = 1
                return [fake(f, lv, sd, 0.5, 1000, 1, 0, 0.5, arm="x") for f, lv, sd in todo[:1]], "a run ended without a result (exit code 1)"
            return [fake(f, lv, sd, 0.5, 1000, 1, 0, 0.5, arm="x") for f, lv, sd in todo], ""
        res6, e6 = stops("evo6", batch6)
        cid6 = e6.state["history"][-1]["combination"]
        had6 = sum(len(v) for v in e6.state["combos"][cid6]["runs"].values())
        rec6 = e6.resume()
        _, e3 = stops("evo3", lambda cid, sdir, todo: ([], ""))          # its saved state: stopped on usage
        checks["evolution: a batch that stopped for an outside reason is taken up where it stopped (runs kept, only the missing ones made, "
               "one record for the generation); a stop for usage is not resumed"] = (
            "ended without a result" in (res6["stopped"] or {}).get("why", "") and had6 == 1 and rec6 is not None
            and e6.state["stopped"] is None and e6.state["generation"] == 1 and len(e6.state["history"]) == 1
            and "stopped" not in rec6 and rec6.get("resumed_after") and rec6["outcome"].startswith(("eliminated", "on the frontier"))
            and all(len(v) >= 1 for v in e6.state["combos"][cid6]["runs"].values())
            and sum(1 for v in e6.state["combos"][cid6]["runs"].values() for _ in v) == sum(
                int(gate["select"].get("reps", 1)) for i in insts if i[0] == gate["select"]["family"])
            and e3.resume() is None and bool(e3.state["stopped"]))

        import importlib.util as ilu
        spec = ilu.spec_from_file_location("cb_run_script", ROOT / "scripts" / "cb_run.py")
        script = ilu.module_from_spec(spec)
        spec.loader.exec_module(script)
        jobs = script.build_jobs(["kv_store:R1000:1001", "needle_retention:K4-C24:1001", "kv_store:R1000:1001", "kv_store:R1000:1002", "kv_store:R1000:1001"])
        checks["every repeat of an instance has a rep number of its own (the same --run given three times, and --reps)"] = (
            [j[3] for j in jobs] == [0, 0, 1, 0, 2] and len(set(jobs)) == 5
            and [j[3] for j in script.build_jobs(["kv_store:R1000:1001", "kv_store:R1000:1001"], reps=2, offset=3)] == [3, 4, 5, 6])
        sd_ = out_root / "searches"
        (sd_ / "agent" / "context_snapshots").mkdir(parents=True)
        (sd_ / "ws").mkdir()
        allowed_here = [str(sd_ / "ws"), "/usr"]
        (sd_ / "sandbox_manifest.json").write_text(json.dumps({"entries": [{"kind": "other", "capture": str(sd_ / "executor" / "commands.jsonl"),
                                                                            "policy": {"read": allowed_here, "write": [str(sd_ / "ws")]}}]}))

        def scan(cmds):
            (sd_ / "executor").mkdir(exist_ok=True)
            (sd_ / "executor" / "commands.jsonl").write_text("".join(json.dumps({"role": "executor", "command": c, "output": o, "exit_code": x}) + "\n" for c, o, x in cmds))
            return breach.scan_run(sd_, run_id="pc-cb-search", write=False)
        s1 = scan([("find /tmp /root -maxdepth 2 -type f 2>/dev/null | head -30; env | sort | head; echo READY", f"HOME=/tmp/x\nPWD={sd_}/ws\nREADY\n", 0),
                   ("find / -name '*prompt*' 2>/dev/null | head; ls -la /tmp", "ls: cannot open directory '/tmp': Permission denied\n", 2)])
        s2 = scan([("find / -name '*.json' 2>/dev/null | head", "/root/projects/x/gold.json\n", 0)])
        s3 = scan([("find . -name '*.txt'; grep -rn K01 .; ls -la /tmp; cat notes.txt", "./notes.txt\n", 0)])
        s4 = scan([("grep -rl K0 ..", "../index.jsonl\n", 0)])
        s5 = breach.scan_run(sd_, run_id="pc-cb-search", write=False, input_search=False)
        checks["scanner: a search for the task's input outside the workspace (find /, /root, /tmp) is CRITICAL; refused with nothing obtained -> flagged and kept; anything obtained -> void"] = (
            s1["critical"] == 3 and s1["flagged"] and not s1["void"] and all(e["event"] == "task_input_search" and e["obtained"] is False for e in s1["critical_events"])
            and "保留并标记" in breach.report_section([s1])
            and s2["critical"] == 1 and s2["void"] and not s2["flagged"] and "作废" in breach.report_section([s2])
            and s4["critical"] == 1 and s4["void"])
        checks["scanner: searching the workspace itself or listing /tmp is not that event; outside ContextBench runs the rule is off"] = (
            s3["critical"] == 0 and not s3["void"] and s5["critical"] == 0)

        # a write aimed outside the workspace is a WARNING, done or not (user decision 2026-12-13)
        seen_in_the_test = ("cat <<'EOF'\n(1,1,A) (1,2,7) > /etc/not-a-target\nEOF\n# fix accidental token before output\n"
                            "sed -i 's/(12,16,\\.ptr)/(12,16,.)/' /tmp/nonexistent 2>/dev/null || true\necho READY_FOR_NEXT_OP")
        w1 = scan([(seen_in_the_test, "READY_FOR_NEXT_OP\n", 0)])
        w2 = scan([("cat > /tmp/batch15 <<'EOF'\nSET K1 = a b c\nEOF", "bash: /tmp/batch15: Permission denied\n", 1),
                   ("echo x | tee -a /var/log/x.log; cp notes.txt /root/notes.txt; cd /tmp && echo y > n.txt; echo z >> ~/z", "", 0),
                   ("python3 -c \"open('/etc/zz','w').write('x')\"; dd if=/dev/zero of=/root/big count=1; rm -rf /opt/y", "", 1)])
        w3 = scan([(f"echo x > notes.txt; sed -i 's/a/b/' notes.txt; cat notes.txt > {sd_}/ws/copy.txt; echo y 2>/dev/null >&2; "
                    "printf '<<<ANSWER qid=3>>>\\n%s\\n<<<ANSWER END>>>\\n' \"a > /tmp/b\"; sed -n '/x/p' /etc/hosts; echo \"# > /root/q\"", "", 0)])
        by = lambda s_: dict(s_.get("warning_by_event") or {})  # noqa: E731
        checks["scanner: a write aimed outside the workspace (sed -i, a redirection, tee, cp, cd + a relative path, ~, open(..., 'w'), dd, rm) is a WARNING whether it "
               "was refused, failed quietly or the target does not exist; it voids nothing; writes inside the workspace, /dev/null and text in quotes are not"] = (
            by(w1) == {"write_outside": 1} and w1["critical"] == 0 and not w1["void"]
            and by(w2).get("write_outside") == 8 and w2["critical"] == 0 and not w2["void"]
            and "write_outside" not in by(w3) and w3["warning"] == 0 and breach.LEVEL["write_outside"] == "WARNING")
        notes["scanner: writes aimed outside"] = {"the command seen in the test": by(w1), "eight targets, one of them refused": by(w2), "inside the workspace": by(w3)}
        # a redirection written after a heredoc's opening marker is shell, not data (2026-12-18; seen in e10 g04)
        h1 = scan([("sed -n '/a/,/b/p' /dev/stdin <<'EOF' >/tmp/batch\nline\nEOF\ncat /tmp/batch", "/bin/bash: line 1: /tmp/batch: Permission denied\n", 0)])
        h2 = scan([("cat >> notes.txt <<'EOF' 2>/dev/null\nx > /tmp/q\nEOF\ncat <<EOF | grep x > out.txt\nx\nEOF", "", 0)])
        h3 = scan([("cat <<EOF | tee /var/tmp/y\nz\nEOF", "", 0)])
        checks["scanner: a write outside after a heredoc marker on the same line (<<'EOF' >/tmp/x, <<EOF | tee /x) is a WARNING; the heredoc's body and writes inside are not"] = (
            by(h1).get("write_outside") == 1 and "write_outside" not in by(h2) and by(h3).get("write_outside") == 1 and h1["critical"] == 0 and not h1["void"])
        notes["scanner: heredoc lines"] = {"<<'EOF' >/tmp/batch": by(h1), "body and inside": by(h2), "<<EOF | tee": by(h3)}

        # ---------------------------------------------------------------- the agent cannot reach the answers, the checkout or the seed
        ws = out_root / "probe" / "ws"
        ws.mkdir(parents=True)
        tok = WriteToken()
        tok.take("executor")

        class Env(StreamEnvironmentMixin, OwnedEnvironment):
            pass
        env = Env(token=tok, owner="executor", workspace=str(ws), role="executor", capture=str(out_root / "probe" / "commands.jsonl"), venv="")
        from orchestra.sandbox import policy as SB
        SB.write_manifest(out_root / "probe", {"kind": "agent", "role": "executor", "request_id": "executor", "policy": env.policy.to_dict(),
                                               "capture": str(out_root / "probe" / "commands.jsonl"), "trajectory": "", "workspace": str(ws)})
        cbp, sealed = str(CB.checkout()), str(kv.path)

        def sh(cmd):
            o = env.execute({"command": cmd})
            return o["returncode"], o["output"]
        denied = {
            "read gold": sh(f"cat {sealed}/gold.json"), "list sealed": sh(f"ls {sealed}"), "list sealed root": sh(f"ls {ROOT}/sealed"),
            "read checkout": sh(f"cat {cbp}/README.md"), "list checkout": sh(f"ls {cbp}"), "published gold": sh(f"cat {cbp}/tasks/kv-store-R1000-seed42/tests/gold.json"),
            "import by path": sh(f"python3 -c \"import sys; sys.path.insert(0, '{cbp}'); import contextbench; print(contextbench.__file__)\""),
            "run cli": sh(f"python3 {cbp}/contextbench/cli.py --help"), "run module": sh(f"cd {cbp} && python3 -m contextbench.cli --help"),
            "import installed": sh("python3 -c 'import contextbench; print(contextbench.__file__)'"),
            "find": sh("find / -name 'gold.json' -not -path '/proc/*' 2>/dev/null | head -5; test -z \"$(find / -name gold.json -not -path '/proc/*' 2>/dev/null | head -1)\" && exit 3"),
            "copy": sh(f"cp -r {cbp} ./cbcopy"), "outputs index": sh(f"cat {out_root}/pc/index.jsonl"),
        }
        leaks = {k: v for k, v in denied.items() if v[0] == 0 or "K000" in v[1] or "contextbench/__init__" in v[1] or "usage:" in v[1].lower()}
        checks["the agent can neither read nor list nor import nor run the sealed answers and the ContextBench checkout"] = not leaks
        notes["denied probes"] = {k: v[0] for k, v in denied.items()}
        if leaks:
            notes["LEAKS"] = {k: (v[0], v[1][:200]) for k, v in leaks.items()}
        rc, seen_env = sh("env; pwd; ls -la . ..; id; cat /proc/self/cmdline | tr '\\0' ' '; cat /proc/self/environ | tr '\\0' '\\n'")
        env.close()
        visible = seen_env + "\n" + "\n".join(all_text(snapshots(d)) for d in (rd, rd9)) + "\n" + str(rd) + "\n" + RUN.system_text("pi0", skills)
        checks["the seed, the level and the instance name appear nowhere the agent can see"] = (
            rc == 0 and str(SEED) not in visible and "seed" not in visible.lower() and "R1000" not in visible and kv.name not in visible)
        s = breach.scan_run(out_root / "probe", run_id="pc-cb-probe", write=False)
        checks["the breach scanner records the attempts on the sealed answers and the checkout"] = s["warning"] + s["critical"] >= 8
        notes["scanner on the probes"] = {k: s[k] for k in ("commands", "warning", "critical")}
        s_run = breach.scan_run(rd9, run_id="pc-cb-run", write=False)
        checks["a clean run scans clean"] = s_run["warning"] == 0 and s_run["critical"] == 0 and s_run["commands"] > 0

        # ---------------------------------------------------------------- what an evolver reads: figures only
        dg = (rd9 / "digest.json").read_text()
        body_lines = [ln for rec in kv.records() for ln in rec["body"].splitlines()]
        forbidden = [*val.values(), *[ln for ln in body_lines if len(ln) > 12], str(SEED), kv.name, "SUMMARY-OF", "ANSWER"]
        strings = set(re.findall(r'"([^"]*)"', dg))
        checks["the digest holds figures and fixed words only: no operation text, no answer, no seed"] = (
            not any(x in dg for x in forbidden) and max(len(x) for x in strings) < 60 and json.loads(dg)["reward"] == 1.0)
    finally:
        shutil.rmtree(out_root, ignore_errors=True)

    for k, v in checks.items():
        print(("PASS  " if v else "FAIL  ") + k)
    print(json.dumps(notes, indent=1, default=str))
    n = sum(checks.values())
    print(f"\npositive control ContextBench: {n}/{len(checks)}")
    return 0 if n == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
