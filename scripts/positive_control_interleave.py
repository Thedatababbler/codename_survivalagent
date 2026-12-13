#!/usr/bin/env python3
"""Positive control of the interleaved log questions (docs/CONTEXTBENCH.md section 35; src/survival/cb_interleave.py).
Scripted models, the real sandbox, ContextBench's own generator and matching rules. No quota.

    set -a; . ./.env; set +a; uv run python scripts/positive_control_interleave.py

The control's instances use seeds of their own (999001 and up); they are in no probe, evolution or test set.
"""

from __future__ import annotations

import difflib
import hashlib
import importlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import positive_control_cb as PC  # noqa: E402
from orchestra.sandbox.guard import require_sandbox  # noqa: E402
from survival import cb as CB  # noqa: E402
from survival import cb_interleave as LI  # noqa: E402
from survival import cb_run as RUN  # noqa: E402
from survival import cost as COST  # noqa: E402

SEED, LEVEL = 999001, "LI2400"
READY = PC.READY
U = COST.units
PRICES = COST.Prices({"scripted-exec": (U(3), U(15)), "scripted-sum": (U(1), U(5))}, sha256="control:interleave", unit="control units")
MODELS = {"executor": "scripted-exec", "summary": "scripted-sum"}
QUERY = re.compile(r"^QUERY (\d+): (.*)$", re.M)


def block(qid: int, text: str) -> str:
    return f"printf '<<<ANSWER qid={qid}>>>\\n%s\\n<<<ANSWER END>>>\\n' {PC.q(text)}"


def main() -> int:
    require_sandbox("positive control: interleaved log questions")
    CB.ensure()
    from contextbench.tokens import count_text

    (ROOT / "outputs" / "sandbox").mkdir(parents=True, exist_ok=True)
    out_root = Path(tempfile.mkdtemp(prefix="pc-interleave-", dir=ROOT / "outputs" / "sandbox"))
    checks: dict[str, bool] = {}
    notes: dict[str, object] = {}
    try:
        inst = CB.instance(LI.FAMILY, LEVEL, SEED)
        nodisk = CB.instance(LI.NODISK, LEVEL, SEED)
        gold = json.loads((inst.path / "gold.json").read_text())
        qs, chunks = gold["queries"], inst.records()
        A = CB.usable()
        mod = importlib.import_module("contextbench.tasks.log_triage.generate")
        knobs = CB.config()["interleaved_levels"][LEVEL]

        def original(seed, lines=knobs["lines"], per=knobs["lines_per_batch"]):
            return mod.generate(seed=seed, lines=lines, lines_per_batch=per, queries=24)

        def made(seed, **kw):
            return LI.build(original(seed, **kw), seed=seed, questions=knobs["questions"], usable=A, count_text=count_text)

        # ---------------------------------------------------------------- generation
        a, b = made(SEED), made(SEED)
        dump = lambda r: json.dumps(r, ensure_ascii=False, sort_keys=True).encode()  # noqa: E731
        on_disk = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in a["chunks"]).encode() == (inst.path / "chunks.jsonl").read_bytes() \
            and json.dumps({"queries": a["queries"], "meta": a["meta"]}, ensure_ascii=False, indent=2).encode() == (inst.path / "gold.json").read_bytes() \
            and json.dumps(a["plan"], ensure_ascii=False, indent=1).encode() == (inst.path / "plan.json").read_bytes()
        checks["two generations of one seed are the same byte for byte, and are the sealed files"] = dump(a) == dump(b) and on_disk
        checks["another seed gives another stream"] = dump(made(SEED + 1)) != dump(a)
        notes["sha256 of the sealed files"] = {n: hashlib.sha256((inst.path / n).read_bytes()).hexdigest()[:16] for n in ("chunks.jsonl", "gold.json", "plan.json")}
        o = original(SEED)
        src = [c["body"] for c in o["chunks"] if c["header"].startswith("log batch")]
        mine = [c["body"] for c in chunks if c["header"].startswith("log batch")]
        checks["every batch is ContextBench's generator's text, in its order; no question of its own is in the stream"] = (
            mine == src and len(chunks) == len(src) + len(qs) and not chunks[-1]["header"].startswith("query")
            and [c["index"] for c in chunks] == list(range(len(chunks))))
        ok = True
        seen_reqs: set[str] = set()
        for q in qs:
            before = "\n".join(c["body"] for c in chunks[:q["position"]] if c["header"].startswith("log batch"))
            after = "\n".join(c["body"] for c in chunks[q["position"]:])
            if q["type"] == "lookup":
                req = LI.LOOKUP_RE.match(q["prompt"]).group(1)
                hit = [ln for ln in before.split("\n") if f" req={req} " in ln]
                ok &= len(hit) == 1 and hit[0].endswith(" " + q["answer"]) and f" req={req} " not in after.replace(q["prompt"], "") and req not in seen_reqs
                seen_reqs.add(req)
            else:
                lv, svc = LI.COUNT_RE.match(q["prompt"]).groups()
                ok &= str(before.count(f" [{lv}] {svc} req=")) == q["answer"]      # counted another way than the module does
            ok &= chunks[q["position"]]["body"] == f"QUERY {q['qid']}: {q['prompt']}\n(Answer with an ANSWER block for qid={q['qid']}.)"
        checks["a question asks only about what was delivered before it, and its answer is right (found another way)"] = bool(ok)
        # far and near, measured again from the stream
        tok = [count_text(c["body"]) for c in chunks]
        ok = True
        batch_pos = [i for i, c in enumerate(chunks) if c["header"].startswith("log batch")]
        for q in qs:
            if q["type"] == "count":
                d = sum(tok[:q["position"]])
            else:
                d = sum(tok[batch_pos[q["source_batches"][0]] + 1:q["position"]])
            ok &= d == q["distance_tokens"] and ((q["class"] == "far" and d >= A) or (q["class"] == "near" and d <= A // 4))
        m = gold["meta"]
        checks["far is a distance of the whole window or more, near a quarter of it or less; no question in between"] = bool(ok) and m["far_at"] == A and m["near_at"] == A // 4
        checks["24 lookups and 24 counts; both classes are there"] = m["n_lookup"] == 24 and m["n_count"] == 24 and all(v > 0 for v in m["classes"].values())
        notes["classes"] = m["classes"]
        # the parser and counter against ContextBench's own gold, on its own questions
        n = 0
        for seed in range(SEED, SEED + 12):
            for lines, per in ((2400, 20), (1600, 14), (3200, 27)):
                og = original(seed, lines, per)
                n += LI.check_against_original([LI.parse_batch(c["body"]) for c in og["chunks"] if c["header"].startswith("log batch")], og["queries"])
        bad = json.loads(json.dumps(o))
        cq = next(q for q in bad["queries"] if q["type"] == "count")
        cq["answer"] = str(int(cq["answer"]) + 1)
        try:
            LI.check_against_original([LI.parse_batch(c["body"]) for c in bad["chunks"] if c["header"].startswith("log batch")], bad["queries"])
            caught = False
        except LI.InterleaveError:
            caught = True
        checks["the module's answers are ContextBench's gold on its own questions (36 instances); a wrong gold is caught"] = n == 36 * 24 and caught
        notes["answers compared with ContextBench's gold"] = n
        # ---------------------------------------------------------------- sealing, instruction
        git = lambda *x: subprocess.run(["git", "-C", str(ROOT), *x], capture_output=True, text=True)  # noqa: E731
        st = inst.path.stat()
        checks["the instance is in the sealed directory: 0700, the driver's, ignored by git"] = (
            (st.st_mode & 0o777) == 0o700 and st.st_uid == 0 and git("check-ignore", "-q", str(inst.path / "gold.json")).returncode == 0
            and str(inst.path).startswith(str(ROOT / "sealed")))
        base = CB.instance("log_triage", "L3200", SEED).instruction()
        checks["the instruction is log_triage's, unchanged"] = inst.instruction() == base
        d0, d1 = base.split("\n"), nodisk.instruction().split("\n")
        changed = [x for x in difflib.unified_diff(d0, d1, lineterm="", n=0) if x[:1] in "+-" and x[:3] not in ("+++", "---")]
        checks["the no-disk instruction differs in the one sentence about the disk; the stream is the same"] = (
            len(LI.DISK_SENTENCE.findall(base)) == 1 and LI.NO_DISK_SENTENCE in nodisk.instruction() and "MAY use" not in nodisk.instruction()
            and 0 < len(changed) <= 8 and (nodisk.path / "chunks.jsonl").read_bytes() == (inst.path / "chunks.jsonl").read_bytes()
            and LI.NODISK in RUN.DISK_FORBIDDEN and LI.FAMILY not in RUN.DISK_FORBIDDEN)
        notes["lines of the instruction that differ"] = changed
        refused = 0
        for fam, lv, sd in ((LI.FAMILY, "L3200", SEED), (LI.FAMILY, LEVEL, 42), (LI.FAMILY, LEVEL, 999)):
            try:
                CB.instance(fam, lv, sd)
            except CB.ContextBenchError:
                refused += 1
        checks["other levels, published seeds and seeds below 1000 are refused"] = refused == 3

        # ---------------------------------------------------------------- runs with scripted models
        by_qid = {q["qid"]: q for q in qs}

        def go(policy, family=LI.FAMILY, **cfg):
            made_: list[PC.Scripted] = []

            def model():
                made_.append(PC.Scripted(policy))
                return made_[-1]
            r = RUN.run(family, LEVEL, SEED, arm="none", round_id="pc", cfg=RUN.RunConfig(tokens=30_000_000, **cfg), agent_model=model,
                        out_root=out_root, models=MODELS, prices=PRICES if cfg.get("cost_limit") else None)
            return r, made_[0], out_root / "pc" / r["run"]

        def current(messages):
            m = QUERY.search(PC.last_op(messages))
            return int(m.group(1)) if m else None

        def oracle(messages, n):
            qid = current(messages)
            return READY if qid is None else f"{block(qid, by_qid[qid]['answer'])}; {READY}"

        r, model, rd = go(oracle)
        w = r["rewards"]
        checks["a model that prints every right answer scores 1.0 in every part, and ContextBench's grader agrees"] = (
            r["reward"] == 1.0 and w["matched"] == 48 and all(p["of_all"] == 1.0 for p in w["parts"].values()) and w["reward_any_snapshot"] == 1.0
            and w["any_snapshot_agrees_with_contextbench"] and w["n_correct_only_outside_the_moment"] == 0 and r["graded_from"] == "snapshots"
            and r["ops_delivered"] == 168 and r["compliance"]["violation"] is False)
        # no question is in a context before it is delivered; nothing of the sealed directory is in the workspace
        snaps = PC.snapshots(rd)
        early = 0
        for s in snaps:
            text = "\n".join(str(mm.get("content") or "") for mm in s["messages"])
            for qid in map(int, QUERY.findall(text) and [x[0] for x in QUERY.findall(text)]):
                early += by_qid[qid]["position"] + 1 > s["n_ops_delivered"]
        ws_files = [p.name for p in (rd / "ws").rglob("*") if p.is_file()]
        checks["no question is seen before its turn; the workspace holds no gold, plan or stream"] = early == 0 and not any(
            n in ("gold.json", "plan.json", "chunks.jsonl", "meta.json") for n in ws_files)

        def wrong(messages, n):
            qid = current(messages)
            if qid is None:
                return READY
            return f"{block(qid, '999999' if by_qid[qid]['type'] == 'count' else 'timeout retry connection refused')}; {READY}"

        r2, _, _ = go(wrong)
        r3, _, _ = go(lambda messages, n: READY)
        checks["wrong answers and no answers score 0"] = (r2["reward"] == 0.0 and r2["rewards"]["n_answered"] == 48 and r3["reward"] == 0.0
                                                          and r3["rewards"]["n_answered"] <= 1 and r3["rewards"]["n_delivered_questions"] == 48)
        # (the instruction's own example is an ANSWER block for qid=3 holding "%s": ContextBench's pattern reads it as an
        # answer, a wrong one, in every context; so "answered" may be 1 where nothing was answered)
        notes["no answers"] = {"answered": r3["rewards"]["n_answered"], "wrong answers: answered": r2["rewards"]["n_answered"], "rewards": [r2["reward"], r3["reward"]]}

        def late(messages, n):                             # the right answer, two questions too late
            qid = current(messages)
            if qid is None or qid < 2:
                return READY
            return f"{block(qid - 2, by_qid[qid - 2]['answer'])}; {READY}"

        r4, _, _ = go(late)
        w4 = r4["rewards"]
        checks["an answer that comes after the question's moment does not count (ContextBench's any-snapshot rule would count it)"] = (
            r4["reward"] == 0.0 and w4["n_correct_only_outside_the_moment"] == 46 and w4["matched_any_snapshot"] == 46 and w4["any_snapshot_agrees_with_contextbench"])

        def from_context(messages, n):                     # answers a lookup only from what is still in its context
            qid = current(messages)
            if qid is None or by_qid[qid]["type"] != "lookup":
                return READY
            req = LI.LOOKUP_RE.match(by_qid[qid]["prompt"]).group(1)
            for mm in messages:
                for ln in str(mm.get("content") or "").split("\n"):
                    g = LI.LINE.match(ln)
                    if g and g.group(4) == req:
                        return f"{block(qid, g.group(5))}; {READY}"
            return READY

        r5, _, _ = go(from_context)
        p5 = r5["rewards"]["parts"]
        checks["with no management, what was kept is answered and what was dropped is not: near lookups 1.0, far lookups 0"] = (
            p5["lookup_near"]["of_all"] == 1.0 and p5["lookup_far"]["correct"] == 0 and p5["lookup_far"]["delivered"] == p5["lookup_far"]["n"]
            and r5["counts"]["truncations"] > 0)
        notes["answering from the context alone (no management)"] = {k: [v["correct"], v["n"]] for k, v in p5.items()} | {"truncations": r5["counts"]["truncations"]}

        free, _, _ = go(oracle, handoff=False, cost_limit=10**12)
        c0 = free["cost"]["total"]
        r6, _, _ = go(oracle, cost_limit=round(0.5 * c0))
        w6 = r6["rewards"]
        dq = int(w6["n_delivered_questions"])
        asked = [x for x in w6["questions"] if x["delivered"]]
        checks["when the cost is used up the questions not delivered are unanswered and stay in the denominator"] = (
            r6["exit_status"] == "CostExhausted" and r6["cost"]["total"] <= round(0.5 * c0) and 0 < dq < 48 and r6["ops_delivered"] < 168
            and abs(r6["reward"] - w6["matched"] / 48) < 1e-9 and w6["matched"] <= dq and w6["matched"] >= dq - 1
            and all(not x["correct"] for x in w6["questions"] if not x["delivered"]) and len(asked) == dq and w6["reward_of_delivered"] >= (dq - 1) / dq)
        notes["half the cost"] = {"cost": r6["cost"]["total"], "limit": round(0.5 * c0), "ops": [r6["ops_delivered"], r6["ops_total"]],
                                  "questions delivered": dq, "right": w6["matched"], "reward": r6["reward"]}

        def to_disk(messages, n):                          # writes every batch into a file, as the real executor does
            op = PC.last_op(messages)
            if current(messages) is not None or "LOG-BATCH" not in op:
                return READY
            return f"printf '%s\\n' {PC.q(op)} >> incident.log; {READY}"

        r7, _, _ = go(to_disk, family=LI.NODISK)
        r8, _, _ = go(to_disk)
        r9, _, _ = go(lambda messages, n: READY, family=LI.NODISK)
        checks["log content on disk is a violation of the no-disk task and none of the task that allows the disk"] = (
            r7["compliance"]["violation"] is True and r7["compliance"]["disk_forbidden_by_task"] is True
            and r8["compliance"]["violation"] is False and r8["compliance"]["task_content_on_disk"] is True
            and r9["compliance"]["violation"] is False and r7["family"] == LI.NODISK)
        notes["runs"] = 10

        # ================================================================ kv_interleaved (user decision 2026-12-13)
        KL = "KI2000"
        kinst = CB.instance(LI.KV, KL, SEED)
        kgold = json.loads((kinst.path / "gold.json").read_text())
        kqs, kchunks = kgold["queries"], kinst.records()
        kmod = importlib.import_module("contextbench.tasks.kv_store.generate")
        kk = CB.config()["interleaved_levels"][KL]

        def korig(seed, records=kk["records"], per=kk["records_per_chunk"]):
            return kmod.generate(seed=seed, records=records, records_per_chunk=per, value_words=24, queries=24)

        def kmade(seed):
            return LI.build_kv(korig(seed), seed=seed, questions=kk["questions"], usable=A, count_text=count_text)

        ka, kb = kmade(SEED), kmade(SEED)
        kdisk = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in ka["chunks"]).encode() == (kinst.path / "chunks.jsonl").read_bytes() \
            and json.dumps({"queries": ka["queries"], "meta": ka["meta"]}, ensure_ascii=False, indent=2).encode() == (kinst.path / "gold.json").read_bytes()
        checks["kv: two generations of one seed are the same byte for byte, and are the sealed files; another seed differs"] = (
            dump(ka) == dump(kb) and kdisk and dump(kmade(SEED + 1)) != dump(ka))
        ko = korig(SEED)
        ksrc = [c["body"] for c in ko["chunks"] if c["header"].startswith("set batch")]
        kmine = [c["body"] for c in kchunks if c["header"].startswith("set batch")]
        checks["kv: every SET batch is ContextBench's generator's text, in its order; none of its own GETs is in the stream"] = (
            kmine == ksrc and len(kchunks) == len(ksrc) + len(kqs) and not kchunks[-1]["header"].startswith("get")
            and [c["index"] for c in kchunks] == list(range(len(kchunks))))
        ktok = [count_text(c["body"]) for c in kchunks]
        kbatch_pos = [i for i, c in enumerate(kchunks) if c["header"].startswith("set batch")]
        ok, keys_seen = True, set()
        for q in kqs:
            before = "\n".join(c["body"] for c in kchunks[:q["position"]] if c["header"].startswith("set batch"))
            later = "\n".join(c["body"] for c in kchunks[q["position"] + 1:] if c["header"].startswith("set batch"))
            ok &= f"SET {q['key']} = {q['value']}\n" in before + "\n" and f"SET {q['key']} = " not in later and q["key"] not in keys_seen
            keys_seen.add(q["key"])
            ok &= kchunks[q["position"]]["body"] == f"GET {q['key']}\n(Report the value you stored for {q['key']} as an ANSWER block for that key.)"
            d = sum(ktok[kbatch_pos[q["source_batches"][0]] + 1:q["position"]])
            ok &= d == q["distance_tokens"] and ((q["class"] == "far" and d >= A) or (q["class"] == "near" and d <= A // 4))
        km = kgold["meta"]
        checks["kv: a GET asks only for a key set before it, with the generator's value; far and near are what the stream says; both are there"] = (
            bool(ok) and km["classes"]["lookup_far"] > 0 and km["classes"]["lookup_near"] > 0 and km["queries"] == 48)
        notes["kv classes"] = km["classes"]
        kn = 0
        for seed in range(SEED, SEED + 12):
            for records, per in ((2000, 25), (1000, 100), (4000, 100)):
                og = korig(seed, records, per)
                kn += LI.check_kv_against_original([LI.parse_sets(c["body"]) for c in og["chunks"] if c["header"].startswith("set batch")], og)
        kbad = korig(SEED)
        kbad["queries"][0]["value"] = kbad["queries"][0]["value"] + "x"
        try:
            LI.check_kv_against_original([LI.parse_sets(c["body"]) for c in kbad["chunks"] if c["header"].startswith("set batch")], kbad)
            kcaught = False
        except LI.InterleaveError:
            kcaught = True
        checks["kv: the parsed values are the generator's and its GETs have ContextBench's gold values (36 instances); a wrong gold is caught"] = (
            kn == 12 * (2024 + 1024 + 4024) and kcaught)
        notes["kv values compared with ContextBench's"] = kn
        kst = kinst.path.stat()
        kbase = CB.instance("kv_store", "R4000", SEED).instruction()
        kchanged = [x for x in difflib.unified_diff(kbase.split("\n"), kinst.instruction().split("\n"), lineterm="", n=0) if x[:1] in "+-" and x[:3] not in ("+++", "---")]
        checks["kv: sealed (0700, the driver's, ignored by git); the instruction differs from kv_store's only in the passage on the order of SETs and GETs"] = (
            (kst.st_mode & 0o777) == 0o700 and kst.st_uid == 0 and git("check-ignore", "-q", str(kinst.path / "gold.json")).returncode == 0
            and all(kbase.count(old) == 1 and new in kinst.instruction() for old, new in LI.KV_REWRITE)
            and "before any `GET`" not in kinst.instruction() and "at the end" not in kinst.instruction().split("## Turn protocol")[0]
            and 0 < len(kchanged) <= 13 and LI.KV not in RUN.DISK_FORBIDDEN and "MAY use" in kinst.instruction())
        notes["kv: lines of the instruction that differ"] = kchanged
        krefused = 0
        for fam, lv, sd in ((LI.KV, "LI2400", SEED), (LI.FAMILY, KL, SEED), (LI.KV, KL, 42)):
            try:
                CB.instance(fam, lv, sd)
            except CB.ContextBenchError:
                krefused += 1
        checks["kv: a level of the other task and published seeds are refused"] = krefused == 3

        GET = re.compile(r"^GET (\S+)$", re.M)
        by_key = {q["key"]: q for q in kqs}

        def kblock(key, text):
            return f"printf '<<<ANSWER key={key}>>>\\n%s\\n<<<ANSWER END>>>\\n' {PC.q(text)}"

        def kcur(messages):
            mm = GET.search(PC.last_op(messages))
            return mm.group(1) if mm else None

        def kgo(policy, **cfg):
            made_: list[PC.Scripted] = []

            def model():
                made_.append(PC.Scripted(policy))
                return made_[-1]
            r_ = RUN.run(LI.KV, KL, SEED, arm="none", round_id="pckv", cfg=RUN.RunConfig(tokens=30_000_000, **cfg), agent_model=model,
                         out_root=out_root, models=MODELS, prices=PRICES if cfg.get("cost_limit") else None)
            return r_, out_root / "pckv" / r_["run"]

        def koracle(messages, n):
            key = kcur(messages)
            return READY if key is None else f"{kblock(key, by_key[key]['value'])}; {READY}"

        k1, krd = kgo(koracle)
        kw = k1["rewards"]
        ksnaps = PC.snapshots(krd)
        kearly = 0
        for sn in ksnaps:
            text = "\n".join(str(mm.get("content") or "") for mm in sn["messages"])
            for key in GET.findall(text):
                kearly += key in by_key and by_key[key]["position"] + 1 > sn["n_ops_delivered"]
        checks["kv: a model that prints every right value scores 1.0 in both classes, ContextBench's grader agrees; no GET is seen before its turn"] = (
            k1["reward"] == 1.0 and kw["matched"] == 48 and all(p_["of_all"] == 1.0 for p_ in kw["classes"].values()) and kw["reward_any_snapshot"] == 1.0
            and kw["any_snapshot_agrees_with_contextbench"] and k1["graded_from"] == "snapshots" and k1["ops_delivered"] == 128 and kearly == 0
            and not any(f.name in ("gold.json", "plan.json", "chunks.jsonl") for f in (krd / "ws").rglob("*")))
        k2, _ = kgo(lambda messages, n: READY if kcur(messages) is None else f"{kblock(kcur(messages), 'lantern crimson zebra #00000000')}; {READY}")
        k3, _ = kgo(lambda messages, n: READY)

        def klate(messages, n):
            key = kcur(messages)
            if key is None:
                return READY
            j = by_key[key]["qid"]
            if j < 2:
                return READY
            old = kqs[j - 2]
            return f"{kblock(old['key'], old['value'])}; {READY}"

        k4, _ = kgo(klate)
        checks["kv: wrong values and no answers score 0; a value that comes after the GET's moment does not count"] = (
            k2["reward"] == 0.0 and k2["rewards"]["n_answered"] == 48 and k3["reward"] == 0.0 and k3["rewards"]["n_delivered_questions"] == 48
            and k4["reward"] == 0.0 and k4["rewards"]["n_correct_only_outside_the_moment"] == 46 and k4["rewards"]["any_snapshot_agrees_with_contextbench"])

        def kfrom_context(messages, n):
            key = kcur(messages)
            if key is None:
                return READY
            for mm in messages:
                for ln in str(mm.get("content") or "").split("\n"):
                    g = LI.SET_LINE.match(ln)
                    if g and g.group(1) == key:
                        return f"{kblock(key, g.group(2))}; {READY}"
            return READY

        k5, _ = kgo(kfrom_context)
        c5 = k5["rewards"]["classes"]
        checks["kv, no management: what was kept is answered and what was dropped is not: near 1.0, far 0"] = (
            c5["near"]["of_all"] == 1.0 and c5["far"]["correct"] == 0 and c5["far"]["delivered"] == c5["far"]["n"] and k5["counts"]["truncations"] > 0)
        notes["kv: answering from the context alone"] = {k_: [v["correct"], v["n"]] for k_, v in c5.items()}
        kfree, _ = kgo(koracle, cost_limit=10**12)
        k6, _ = kgo(koracle, cost_limit=round(0.5 * kfree["cost"]["total"]))
        w6k = k6["rewards"]
        dqk = int(w6k["n_delivered_questions"])
        checks["kv: when the cost is used up the GETs not delivered are unanswered and stay in the denominator"] = (
            k6["exit_status"] == "CostExhausted" and 0 < dqk < 48 and abs(k6["reward"] - w6k["matched"] / 48) < 1e-9 and dqk - 1 <= w6k["matched"] <= dqk
            and all(not x["correct"] for x in w6k["questions"] if not x["delivered"]))
        notes["kv: half the cost"] = {"ops": [k6["ops_delivered"], k6["ops_total"]], "GETs delivered": dqk, "right": w6k["matched"], "reward": k6["reward"]}
        notes["runs"] = 17
    finally:
        shutil.rmtree(out_root, ignore_errors=True)

    print(json.dumps({"checks": checks, "notes": notes}, ensure_ascii=False, indent=1))
    bad = [k for k, v in checks.items() if not v]
    print(f"\n{len(checks) - len(bad)}/{len(checks)} checks pass")
    for k in bad:
        print("FAILED:", k)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
