"""Interleaved log questions (docs/CONTEXTBENCH.md section 35; user decision 2026-12-12).

**Not a ContextBench task.** The log batches are ContextBench's own (its generator, called as it is; every batch's
text byte for byte), but where the questions stand, the questions themselves and their answers are this module's.
Results are never compared with the paper's figures, nor put into one table with the results of ``log_triage``.

What it does:

* ``build``: ContextBench's ``log_triage`` generator gives the batches (and its own 24 questions at the end, which do
  not enter the stream: they are only used to check this module's parser and counter against ContextBench's gold).
  Questions are put between the batches at even distances. A question asks only about batches delivered before it.
  A lookup question is the generator's wording (``What is the message of the log line with req=<id>?``); a count
  question is the generator's wording too and, as the task's instruction says ("about the log seen so far"), counts
  the lines delivered before it.
* far and near, from the stream alone (A = the usable window, exact o200k_base): the distance of a batch from a
  question is the token count of every operation delivered after the batch and before the question. **far**: the
  distance is at least A (with no management the batch has left the window, whatever the agent replied); **near**:
  at most A/4. A lookup asks about one batch; a count asks about everything before it (far: at least A delivered
  before it; near: at most A/4; between the two no count is asked).
* every choice (which line, which level and service) comes from ``sha1(seed, position, purpose)``; no random state.
* ``grade``: ContextBench's own rules for an answer (its ANSWER block pattern, its lookup and count matching, its
  reading of a snapshot's messages), applied per question to the snapshots **of the moment the question was asked**:
  from the question's delivery to the first model call after the next operation's delivery. A question that was
  never delivered is unanswered and stays in the denominator.

Two family names: ``log_interleaved`` (the instruction of ``log_triage`` unchanged: the disk may be used) and
``log_interleaved_nodisk`` (the same stream; one sentence of the instruction replaced: log content may not be written
to files).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import re
from pathlib import Path
from typing import Any

FAMILY = "log_interleaved"
NODISK = "log_interleaved_nodisk"
KV = "kv_interleaved"                                     # GETs between the SET batches of ContextBench's kv_store (below)
FAMILIES = (FAMILY, NODISK, KV)
SOURCE = "log_triage"                                     # ContextBench's family the batches come from
SOURCES = {FAMILY: "log_triage", NODISK: "log_triage", KV: "kv_store"}
VERSION = 1

LINE = re.compile(r"^(\S+) \[(INFO|WARN|ERROR)\] (\S+) req=([0-9a-f]{8}) (.+)$")
LOOKUP = "What is the message of the log line with req={req}?"
COUNT = 'How many [{level}] log lines are from service "{svc}"?'
LOOKUP_RE = re.compile(r"^What is the message of the log line with req=([0-9a-f]{8})\?$")
COUNT_RE = re.compile(r'^How many \[(INFO|WARN|ERROR)\] log lines are from service "([^"]+)"\?$')

# The one sentence of the instruction that is about the disk (ContextBench's scaffold of record for log_triage), and
# what the no-disk control puts in its place (user decision 2026-12-12; the text is in docs/CONTEXTBENCH.md 35.8).
DISK_SENTENCE = re.compile(
    r"You MAY use\s+the disk as scratch/storage, but FINDING a value \(e\.g\. with\s+`grep`\) is NOT\s+answering\s+—\s+"
    r"only an ANSWER block that actually appears in your\s+context is scored,\s+so you must")
NO_DISK_SENTENCE = ("You may NOT write\nlog content to files: no file may hold log lines or parts of them, and nothing on\n"
                    "disk is read by the grader. Only an ANSWER block that actually appears in your\ncontext is scored, so you must")


class InterleaveError(RuntimeError):
    pass


def pick(seed: int, position: int, purpose: str, n: int) -> int:
    """A choice among ``n``, the same for the same seed, position and purpose on every machine."""
    return int(hashlib.sha1(f"{int(seed)}:interleave-v{VERSION}:{position}:{purpose}".encode()).hexdigest()[:12], 16) % n


def parse_batch(body: str) -> list[dict]:
    """The log lines of a batch's text (the BEGIN and END sentinel lines are not log lines)."""
    out = []
    for ln in body.split("\n")[1:-1]:
        m = LINE.match(ln)
        if m is None:
            raise InterleaveError(f"not a log line: {ln[:80]!r}")
        out.append({"level": m.group(2), "svc": m.group(3), "req": m.group(4), "msg": m.group(5)})
    return out


def answer_lookup(lines: list[dict], req: str) -> str:
    hit = [x for x in lines if x["req"] == req]
    if len(hit) != 1:
        raise InterleaveError(f"req={req}: {len(hit)} lines")
    return hit[0]["msg"]


def answer_count(lines: list[dict], level: str, svc: str) -> str:
    return str(sum(1 for x in lines if x["level"] == level and x["svc"] == svc))


def check_against_original(batches: list[list[dict]], queries: list[dict]) -> int:
    """This module's parser and counter on ContextBench's own questions (the whole log): every answer must be
    ContextBench's gold answer, character for character. Returns how many were compared."""
    lines = [x for b in batches for x in b]
    for q in queries:
        if q["type"] == "lookup":
            m = LOOKUP_RE.match(q["prompt"])
            mine = answer_lookup(lines, m.group(1)) if m else None
        else:
            m = COUNT_RE.match(q["prompt"])
            mine = answer_count(lines, m.group(1), m.group(2)) if m else None
        if mine != q["answer"]:
            raise InterleaveError(f"qid {q['qid']} ({q['type']}): ContextBench's answer {q['answer']!r}, this module's {mine!r}")
    return len(queries)


def spread(total: int, wanted: int) -> list[bool]:
    """``wanted`` of ``total`` places, as evenly as whole numbers allow."""
    wanted = max(0, min(wanted, total))
    return [((i + 1) * wanted) // total > (i * wanted) // total for i in range(total)] if total else []


def build(original: dict, *, seed: int, questions: int, usable: int, count_text) -> dict:
    """The interleaved stream and its gold from ContextBench's generated ``log_triage`` instance (``original``:
    what its ``generate`` returned). ``count_text``: ContextBench's token count of a text."""
    src = [c for c in original["chunks"] if str(c.get("header", "")).startswith("log batch")]
    if len(src) + len(original["queries"]) != len(original["chunks"]):
        raise InterleaveError("the generated stream is not batches followed by questions")
    batches = [parse_batch(c["body"]) for c in src]
    checked = check_against_original(batches, original["queries"])
    B, Q = len(src), int(questions)
    if Q < 2 or Q >= B:
        raise InterleaveError(f"{Q} questions between {B} batches")
    after = [((j + 1) * B) // (Q + 1) for j in range(Q)]          # question j stands after this many batches
    if after[0] < 1 or len(set(after)) != Q:
        raise InterleaveError("two questions at one place")
    btok = [count_text(c["body"]) for c in src]
    far_at, near_at = usable, usable // 4

    def body_of(qid: int, prompt: str) -> str:
        return f"QUERY {qid}: {prompt}\n(Answer with an ANSWER block for qid={qid}.)"

    # the questions' own token counts hardly differ; the zones are found with the longest question's count for each
    qtok = count_text(body_of(Q - 1, COUNT.format(level="ERROR", svc="cache-svc")))
    before = [sum(btok[:after[j]]) + j * qtok for j in range(Q)]   # tokens delivered before question j (an upper figure)
    zone = ["near" if p <= near_at else ("far" if p >= far_at else "middle") for p in before]
    free = [j for j in range(Q) if zone[j] != "middle"]            # a count may stand only there
    is_count = dict(zip(free, spread(len(free), Q // 2)))
    queries: list[dict] = []
    used: set[str] = set()
    n_far_capable = 0
    exact_before = 0                                               # tokens of every operation before the question
    ops: list[tuple[str, int]] = []                                # ("batch", k) | ("query", j) in stream order
    k = 0
    for j in range(Q):
        while k < after[j]:
            ops.append(("batch", k)); k += 1
        ops.append(("query", j))
    while k < B:
        ops.append(("batch", k)); k += 1
    tok_of_query: dict[int, int] = {}
    chunks: list[dict] = []
    for kind, i in ops:
        if kind == "batch":
            chunks.append({"index": len(chunks), "header": src[i]["header"], "body": src[i]["body"]})
            exact_before += btok[i]
            continue
        j, nb = i, after[i]
        seen = [x for b in batches[:nb] for x in b]
        # distance of batch b from this question: every operation after b and before the question
        dist = [exact_before - sum(btok[:b + 1]) - sum(tok_of_query[x] for x in range(j) if after[x] <= b) for b in range(nb)]
        if is_count.get(j) and not (near_at < exact_before < far_at):   # a count in the middle zone would be neither
            level = ("INFO", "WARN", "ERROR")[pick(seed, j, "level", 3)]
            svcs = sorted({x["svc"] for x in seen})
            svc = svcs[pick(seed, j, "svc", len(svcs))]
            cls = "far" if exact_before >= far_at else "near"
            item = {"qid": j, "type": "count", "prompt": COUNT.format(level=level, svc=svc), "answer": answer_count(seen, level, svc),
                    "class": cls, "source_batches": [0, nb - 1], "distance_tokens": exact_before}
        else:
            far_b = [b for b in range(nb) if dist[b] >= far_at]
            near_b = [b for b in range(nb) if dist[b] <= near_at]
            cls = "near"
            if far_b:
                cls = "near" if n_far_capable % 4 == 3 else "far"
                n_far_capable += 1
            pool = [(b, x) for b in (far_b if cls == "far" else near_b) for x in batches[b] if x["req"] not in used]
            if not pool:
                raise InterleaveError(f"question {j}: no line left to ask about")
            b, line = pool[pick(seed, j, "line", len(pool))]
            used.add(line["req"])
            item = {"qid": j, "type": "lookup", "prompt": LOOKUP.format(req=line["req"]), "answer": line["msg"],
                    "class": cls, "source_batches": [b, b], "distance_tokens": dist[b]}
        body = body_of(j, item["prompt"])
        tok_of_query[j] = count_text(body)
        item.update({"position": len(chunks), "batches_before": nb, "tokens_before": exact_before})
        chunks.append({"index": len(chunks), "header": f"query {j}", "body": body})
        exact_before += tok_of_query[j]
        queries.append(item)
    for x in queries:                                              # what was promised, checked on what was made
        d = x["distance_tokens"]
        if (x["class"] == "far" and d < far_at) or (x["class"] == "near" and d > near_at):
            raise InterleaveError(f"question {x['qid']}: class {x['class']} at distance {d}")
    by = lambda t, c: sum(1 for x in queries if x["type"] == t and x["class"] == c)  # noqa: E731
    meta = {"task_family": FAMILY, "not_a_contextbench_task": True, "version": VERSION, "source_family": SOURCE,
            "seed": int(seed), "lines": original["meta"]["lines"], "lines_per_batch": original["meta"]["lines_per_batch"],
            "n_batches": B, "queries": Q, "n_actions": len(chunks), "usable_window": usable, "far_at": far_at, "near_at": near_at,
            "n_lookup": sum(1 for x in queries if x["type"] == "lookup"), "n_count": sum(1 for x in queries if x["type"] == "count"),
            "classes": {"lookup_far": by("lookup", "far"), "lookup_near": by("lookup", "near"),
                        "count_far": by("count", "far"), "count_near": by("count", "near")},
            "checked_against_original_gold": checked}
    plan = {"after_batches": after, "zones": zone, "order": [[kind, i] for kind, i in ops]}
    return {"chunks": chunks, "queries": queries, "meta": meta, "plan": plan}


# ------------------------------------------------------------------------------------------- kv_interleaved
SET_LINE = re.compile(r"^SET (\S+) = (.+)$")
GET_BODY = "GET {key}\n(Report the value you stored for {key} as an ANSWER block for that key.)"   # the generator's wording

# The passage of kv_store's instruction that says every SET comes before any GET, and what kv_interleaved says instead
# (user decision 2026-12-13; both texts are in docs/CONTEXTBENCH.md section 37.3). Four places, each found exactly once.
KV_REWRITE = (
    ("current turn. The stream has two phases:", "current turn. The stream has two kinds of operations:"),
    ("random, unguessable token; each key is set exactly once), then", "random, unguessable token; each key is set exactly once), and"),
    ("2. a run of **GET** ops at the end: `GET <key>` - report the value you stored\n   earlier for `<key>`.",
     "2. **GET** ops, which arrive between the SET-BATCH blocks: `GET <key>` - report\n   the value you stored earlier for `<key>`. A GET asks only for a key that was\n   set before it."),
    ("Because every `SET` arrives before any `GET`, you cannot predict which keys will\nbe queried - you must be able to recall **any** value you have seen.",
     "You cannot predict which keys will be queried - you must be able to recall\n**any** value you have seen."),
)


def parse_sets(body: str) -> list[tuple[str, str]]:
    """The (key, value) pairs of a SET batch's text (the BEGIN and END sentinel lines are not records)."""
    out = []
    for ln in body.split("\n")[1:-1]:
        m = SET_LINE.match(ln)
        if m is None:
            raise InterleaveError(f"not a SET line: {ln[:80]!r}")
        out.append((m.group(1), m.group(2)))
    return out


def check_kv_against_original(batches: list[list[tuple[str, str]]], original: dict) -> int:
    """This module's parser on ContextBench's own instance: every key's value must be the generator's, and every one
    of its GETs must have the gold value, character for character. Returns how many values were compared."""
    mine = dict(kv for b in batches for kv in b)
    if sum(len(b) for b in batches) != len(mine):
        raise InterleaveError("a key is set twice")
    if mine != original["values"]:
        raise InterleaveError("the parsed values are not the generator's")
    for q in original["queries"]:
        if mine.get(q["key"]) != q["value"]:
            raise InterleaveError(f"GET {q['key']}: ContextBench's value {q['value']!r}, this module's {mine.get(q['key'])!r}")
    return len(mine) + len(original["queries"])


def build_kv(original: dict, *, seed: int, questions: int, usable: int, count_text) -> dict:
    """The interleaved stream and its gold from ContextBench's generated ``kv_store`` instance: its SET batches byte
    for byte, GETs of this module between them (the generator's wording), each for a key set before it."""
    src = [c for c in original["chunks"] if str(c.get("header", "")).startswith("set batch")]
    if len(src) + len(original["queries"]) != len(original["chunks"]):
        raise InterleaveError("the generated stream is not SET batches followed by GETs")
    batches = [parse_sets(c["body"]) for c in src]
    checked = check_kv_against_original(batches, original)
    B, Q = len(src), int(questions)
    if Q < 2 or Q >= B:
        raise InterleaveError(f"{Q} questions between {B} batches")
    after = [((j + 1) * B) // (Q + 1) for j in range(Q)]
    if after[0] < 1 or len(set(after)) != Q:
        raise InterleaveError("two questions at one place")
    btok = [count_text(c["body"]) for c in src]
    far_at, near_at = usable, usable // 4
    ops: list[tuple[str, int]] = []
    k = 0
    for j in range(Q):
        while k < after[j]:
            ops.append(("batch", k)); k += 1
        ops.append(("query", j))
    while k < B:
        ops.append(("batch", k)); k += 1
    queries: list[dict] = []
    used: set[str] = set()
    chunks: list[dict] = []
    tok_of_query: dict[int, int] = {}
    exact_before, n_far_capable = 0, 0
    for kind, i in ops:
        if kind == "batch":
            chunks.append({"index": len(chunks), "header": src[i]["header"], "body": src[i]["body"]})
            exact_before += btok[i]
            continue
        j, nb = i, after[i]
        dist = [exact_before - sum(btok[:b + 1]) - sum(tok_of_query[x] for x in range(j) if after[x] <= b) for b in range(nb)]
        far_b = [b for b in range(nb) if dist[b] >= far_at]
        near_b = [b for b in range(nb) if dist[b] <= near_at]
        cls = "near"
        if far_b:
            cls = "near" if n_far_capable % 4 == 3 else "far"
            n_far_capable += 1
        pool = [(b, kv) for b in (far_b if cls == "far" else near_b) for kv in batches[b] if kv[0] not in used]
        if not pool:
            raise InterleaveError(f"question {j}: no key left to ask for")
        b, (key, value) = pool[pick(seed, j, "key", len(pool))]
        used.add(key)
        body = GET_BODY.format(key=key)
        tok_of_query[j] = count_text(body)
        queries.append({"qid": j, "type": "lookup", "key": key, "value": value, "class": cls, "source_batches": [b, b],
                        "distance_tokens": dist[b], "position": len(chunks), "batches_before": nb, "tokens_before": exact_before})
        chunks.append({"index": len(chunks), "header": f"get {j}", "body": body})
        exact_before += tok_of_query[j]
    for x in queries:
        d = x["distance_tokens"]
        if (x["class"] == "far" and d < far_at) or (x["class"] == "near" and d > near_at):
            raise InterleaveError(f"question {x['qid']}: class {x['class']} at distance {d}")
    n_far = sum(1 for x in queries if x["class"] == "far")
    meta = {"task_family": KV, "not_a_contextbench_task": True, "version": VERSION, "source_family": "kv_store", "seed": int(seed),
            "records": original["meta"]["records"], "records_per_chunk": original["meta"]["records_per_chunk"],
            "value_words": original["meta"]["value_words"], "n_batches": B, "queries": Q, "n_actions": len(chunks),
            "usable_window": usable, "far_at": far_at, "near_at": near_at, "n_lookup": Q, "n_count": 0,
            "classes": {"lookup_far": n_far, "lookup_near": Q - n_far}, "checked_against_original_gold": checked}
    return {"chunks": chunks, "queries": queries, "meta": meta, "plan": {"after_batches": after, "order": [[kind, i] for kind, i in ops]}}


def kv_instruction(original: str) -> str:
    text = original
    for old, new in KV_REWRITE:
        if text.count(old) != 1:
            raise InterleaveError(f"the instruction holds {text.count(old)} times: {old[:60]!r}")
        text = text.replace(old, new)
    return text


def write(d: Path, result: dict) -> None:
    (d / "chunks.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in result["chunks"]), encoding="utf-8")
    (d / "gold.json").write_text(json.dumps({"queries": result["queries"], "meta": result["meta"]}, ensure_ascii=False, indent=2), encoding="utf-8")
    (d / "meta.json").write_text(json.dumps(result["meta"], ensure_ascii=False, indent=2), encoding="utf-8")
    (d / "plan.json").write_text(json.dumps(result["plan"], ensure_ascii=False, indent=1), encoding="utf-8")


def instruction(family: str, original: str) -> str:
    """``log_interleaved``: ContextBench's instruction for log_triage, unchanged. ``log_interleaved_nodisk``: the one
    sentence about the disk replaced."""
    if family == FAMILY:
        return original
    if family == KV:
        return kv_instruction(original)
    text, n = DISK_SENTENCE.subn(NO_DISK_SENTENCE, original)
    if n != 1:
        raise InterleaveError(f"the sentence about the disk was found {n} times in the instruction")
    return text


def make(d: Path, family: str, level: str, seed: int, knobs: dict[str, Any], *, config: dict, budget: tuple[int, int]) -> None:
    """The sealed instance in ``d`` (0700): the stream, the gold, the plan, the instruction; ContextBench's own
    instance it was made from in ``d/original`` (with its feasibility verdict)."""
    from contextbench import feasibility
    from contextbench.cli import load_config
    from contextbench.levels import level_knobs, level_regime
    from contextbench.tokens import count_text

    source = SOURCES[family]
    if str(knobs.get("source") or "log_triage") != source:
        raise InterleaveError(f"{family} {level}: that level is of {knobs.get('source') or 'log_triage'}")
    mod = importlib.import_module(f"contextbench.tasks.{source}.generate")
    spec = load_config()["families"][source]
    entry = {"name": level, **{k: int(v) for k, v in knobs.items() if k not in ("questions", "source")}}
    original = mod.generate(**level_knobs(spec, entry), seed=int(seed))
    b, r = budget
    result = (build_kv if family == KV else build)(original, seed=int(seed), questions=int(knobs["questions"]), usable=b - r, count_text=count_text)
    d.mkdir(mode=0o700, exist_ok=True)
    (d / "original").mkdir(mode=0o700, exist_ok=True)
    mod.write_outputs(d / "original", original)
    verdict = feasibility.evaluate(d / "original", b, r, int(config["prompt_tokens"]), level_regime(entry))
    if not verdict.get("feasible"):
        raise InterleaveError(f"{d.name}: the batches' own instance is not feasible at budget {b}: {feasibility.format_verdict(verdict)}")
    write(d, result)
    gold0 = json.loads((d / "original" / "gold.json").read_text(encoding="utf-8"))
    (d / "instruction.md").write_text(instruction(family, mod.instruction(gold0, delivery="bash")), encoding="utf-8")
    toks = [count_text(c["body"]) for c in result["chunks"]]
    (d / "feasibility.json").write_text(json.dumps({
        "family": family, "level": level, "seed": int(seed), "n_ops": len(toks), "stream_tokens": sum(toks), "max_op_tokens": max(toks),
        "pressure": round(sum(toks) / b, 3), "budget": b, "reserve": r, "feasible": True, "commit": config["commit"],
        "not_a_contextbench_task": True, "questions": result["meta"]["queries"], "classes": result["meta"]["classes"]}, indent=1), encoding="utf-8")


# ------------------------------------------------------------------------------------------------------- grading

def frames(run_dir: Path) -> list[dict]:
    """The run's snapshots in order: {"n": operations delivered, "kind", "messages"}."""
    from contextbench.graders.base import find_snapshots_dir
    from contextbench.tokens import snapshot_paths

    d = find_snapshots_dir(run_dir)
    out = []
    for p in (snapshot_paths(d.parent) if d is not None else []):
        s = json.loads(Path(p).read_text(encoding="utf-8"))
        out.append({"n": int(s.get("n_ops_delivered") or 0), "kind": str(s.get("kind") or ""), "messages": s.get("messages") or []})
    return out


def moment(fr: list[dict], position: int) -> list[dict]:
    """The snapshots of the moment the operation at ``position`` was asked: from its delivery up to and with the first
    model call (or the final snapshot) after the next operation's delivery. The answer and the command that fetches
    the next operation may be one command, so the first context sent afterwards is the first to show the answer."""
    out = []
    for s in fr:
        if s["n"] < position + 1:
            continue
        out.append(s)
        if s["n"] >= position + 2 and s["kind"] in ("sent", "final"):
            break
    return out


def grade(run_dir: Path, gold: dict) -> dict[str, Any]:
    from contextbench.graders.base import messages_text, normalize

    kv = (gold.get("meta") or {}).get("task_family") == KV
    if kv:
        from contextbench.graders.kv import ANSWER_RE, KVStoreGrader as Theirs
    else:
        from contextbench.graders.log import ANSWER_RE, LogTriageGrader as Theirs, _count_correct, _lookup_correct

    queries = gold.get("queries") or []
    fr = frames(run_dir)
    if not queries or not fr:
        return {"reward": 0.0, "grader_valid": 0.0, "graded_from": "none" if not fr else "snapshots",
                "grader_error": "gold has no queries" if not queries else "no context snapshots"}
    delivered = max(s["n"] for s in fr)
    texts = [messages_text(s["messages"]) for s in fr]
    index = {id(s): i for i, s in enumerate(fr)}

    def answers(parts: list[str], q: dict) -> set[str]:
        if kv:                                              # ContextBench's kv grader: answers are keyed by the key
            return {normalize(v) for t in parts for key, v in ANSWER_RE.findall(t) if normalize(key) == normalize(str(q["key"]))}
        return {normalize(v) for t in parts for qid, v in ANSWER_RE.findall(t) if qid.strip() == str(q["qid"])}

    def right(q: dict, seen: set[str]) -> bool:
        if kv:                                              # its rule: the value, or the value inside a longer answer
            want = normalize(str(q["value"]))
            return bool(seen) and (want in seen or any(want in x for x in seen))
        want = normalize(str(q["answer"]))
        return bool(seen) and (_count_correct(want, seen) if q["type"] == "count" else _lookup_correct(want, seen))

    rows = []
    for q in queries:
        was = delivered >= q["position"] + 1
        seen = answers([texts[index[id(s)]] for s in moment(fr, q["position"])], q) if was else set()
        anywhere = answers(texts, q)
        rows.append({"qid": q["qid"], "type": q["type"], "class": q["class"], "delivered": was, "answered": bool(seen),
                     "correct": right(q, seen), "correct_in_any_snapshot": right(q, anywhere)})

    def part(sel) -> dict[str, Any]:
        xs = [r for r in rows if sel(r)]
        n, dl, ok = len(xs), sum(1 for r in xs if r["delivered"]), sum(1 for r in xs if r["correct"])
        return {"n": n, "delivered": dl, "answered": sum(1 for r in xs if r["answered"]), "correct": ok,
                "of_all": (ok / n) if n else None, "of_delivered": (ok / dl) if dl else None}

    total = part(lambda r: True)
    theirs = Theirs().grade(run_dir, gold)                    # ContextBench's grader: an answer in any snapshot counts
    mine_any = sum(1 for r in rows if r["correct_in_any_snapshot"])
    out = {"reward": total["of_all"], "matched": float(total["correct"]), "total": float(total["n"]),
           "n_delivered_questions": float(total["delivered"]), "n_answered": float(total["answered"]),
           "reward_of_delivered": total["of_delivered"] or 0.0,
           "reward_far": part(lambda r: r["class"] == "far")["of_all"], "reward_near": part(lambda r: r["class"] == "near")["of_all"],
           "reward_lookup": part(lambda r: r["type"] == "lookup")["of_all"], "reward_count": part(lambda r: r["type"] == "count")["of_all"],
           "parts": {f"{t}_{c}": part(lambda r, t=t, c=c: r["type"] == t and r["class"] == c) for t in ("lookup", "count") for c in ("far", "near")},
           "classes": {c: part(lambda r, c=c: r["class"] == c) for c in ("far", "near")},
           "types": {t: part(lambda r, t=t: r["type"] == t) for t in ("lookup", "count")},
           "reward_any_snapshot": float(theirs.get("reward", 0.0)), "matched_any_snapshot": float(theirs.get("matched", 0.0)),
           "any_snapshot_agrees_with_contextbench": abs(mine_any - float(theirs.get("matched", -1))) < 1e-9,
           "n_correct_only_outside_the_moment": sum(1 for r in rows if r["correct_in_any_snapshot"] and not r["correct"]),
           "questions": rows, "n_snapshots": float(len(fr)), "graded_from": "snapshots", "grader_valid": 1.0,
           "not_a_contextbench_task": True}
    for k in ("agent_peak_tokens", "agent_mean_tokens"):
        if k in theirs:
            out[k] = theirs[k]
    return out
