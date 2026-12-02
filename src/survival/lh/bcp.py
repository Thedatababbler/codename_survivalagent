"""BrowseComp-Plus on the local stack: the adapter (docs/survival_local_handoff.md 2.6).

Nothing of the dataset is rewritten here. ``prepare`` takes the upstream's own files (the corpus as the upstream
publishes it, the queries as the upstream's ``decrypt_dataset.py`` writes them, the judge prompt from the pinned
checkout) and puts them where this stack reads them:

- the corpus becomes a keyword index (sqlite FTS5, BM25 ranking; CPU only) under ``paths.bcp_corpus``. It holds
  document ids, urls and texts and nothing of a query: the agent's ``search`` and ``open`` read it;
- questions and answers go to the sealed directory (``paths.bcp_sealed``, 0700): the agent user cannot read it, and
  the driver hands a session the question texts only;
- every question is assigned to ``evolve``, ``dev`` or ``test`` by a fixed hash rule; the assignment is written to
  the sealed record and nowhere else. Reading the test set needs ``allow_test=True`` and is logged;
- chains of questions (2.4b) are built by a fixed hash rule too, each in two orders.

A dataset is a pair (sealed directory, corpus directory); the fixture of the positive controls is another pair.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sqlite3
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from orchestra import site as SITE

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs" / "bcp.yaml"
SPLITS = ("evolve", "dev", "test")


class DatasetError(RuntimeError):
    pass


def config() -> dict[str, Any]:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Dataset:
    sealed: Path
    corpus: Path

    @property
    def index(self) -> Path:
        return self.corpus / "index.sqlite"


def default() -> Dataset:
    return Dataset(SITE.get_path("paths.bcp_sealed"), SITE.get_path("paths.bcp_corpus"))


def _h(*parts: str) -> str:
    return hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()


def split_of(query_id: str, salt: str, shares: dict[str, float]) -> str:
    x = int(_h(salt, str(query_id)), 16) / float(1 << 256)
    acc = 0.0
    for name in SPLITS:
        acc += float(shares[name])
        if x < acc:
            return name
    return SPLITS[-1]


# ---------------------------------------------------------------------------------------------- reading the upstream's files

def read_rows(path: Path) -> Iterator[dict[str, Any]]:
    """Rows of a ``.jsonl`` file, or of a ``.parquet`` file or a directory of them (needs ``pyarrow``)."""
    path = Path(path)
    files = sorted(path.glob("*.parquet")) + sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    if not files:
        raise DatasetError(f"{path}: no .jsonl or .parquet file")
    for f in files:
        if f.suffix == ".jsonl":
            with f.open(encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        yield json.loads(line)
        elif f.suffix == ".parquet":
            try:
                import pyarrow.parquet as pq
            except ImportError:
                raise DatasetError("reading parquet needs pyarrow (uv sync --extra bcp), or convert the files to .jsonl") from None
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=512):
                yield from batch.to_pylist()
        else:
            raise DatasetError(f"{f}: not .jsonl or .parquet")


def judge_prompt_from_checkout(checkout: Path) -> str:
    """The upstream's judge prompt, read from its source file without running it."""
    cfg = config()["upstream"]
    src = Path(checkout) / cfg["judge_prompt_file"]
    if not src.is_file():
        raise DatasetError(f"{src}: not found in the upstream checkout")
    for node in ast.walk(ast.parse(src.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == cfg["judge_prompt_name"] for t in node.targets):
            try:
                value = ast.literal_eval(node.value)
            except ValueError:
                break
            if isinstance(value, str):
                return value
    raise DatasetError(f"{src}: no text constant {cfg['judge_prompt_name']}")


def check_judge_prompt(text: str) -> None:
    import string

    want = set(config()["adapter"]["judge_fields"])
    have = {f for _, f, _, _ in string.Formatter().parse(text) if f}
    if have != want:
        raise DatasetError(f"the judge prompt has the placeholders {sorted(have)}, not {sorted(want)}; stop and report")


# ---------------------------------------------------------------------------------------------- prepare

def build_index(rows: Iterable[dict[str, Any]], corpus: Path) -> int:
    """The keyword index. Directories and file are made readable for the agent user (they are this program's own,
    newly made; nothing that exists is changed)."""
    corpus = Path(corpus)
    corpus.mkdir(parents=True, exist_ok=True)
    os.chmod(corpus, 0o755)
    tmp = corpus / "index.sqlite.tmp"
    if tmp.exists():
        tmp.unlink()
    con = sqlite3.connect(tmp)
    con.execute("create table docs(docid text unique not null, url text, text text not null)")
    con.execute("create virtual table fts using fts5(text, content='docs', content_rowid='rowid', tokenize='unicode61')")
    n = 0
    for r in rows:
        docid, text = str(r["docid"]), str(r.get("text") or "")
        cur = con.execute("insert into docs(docid, url, text) values (?, ?, ?)", (docid, str(r.get("url") or ""), text))
        con.execute("insert into fts(rowid, text) values (?, ?)", (cur.lastrowid, text))
        n += 1
        if n % 5000 == 0:
            con.commit()
    con.commit()
    con.execute("insert into fts(fts) values ('optimize')")
    con.commit()
    con.close()
    os.chmod(tmp, 0o644)
    tmp.replace(corpus / "index.sqlite")
    (corpus / "index.json").write_text(json.dumps({"documents": n, "engine": "sqlite FTS5 (unicode61), bm25()",
                                                    "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}), encoding="utf-8")
    os.chmod(corpus / "index.json", 0o644)
    return n


def seal(queries: Iterable[dict[str, Any]], judge_prompt: str, ds: Dataset, *, salt: str | None = None,
         shares: dict[str, float] | None = None, source: dict[str, Any] | None = None) -> dict[str, int]:
    """Questions, answers, the split and the judge prompt into the sealed directory."""
    cfg = config()["adapter"]
    salt, shares = salt or cfg["split_salt"], shares or cfg["split_shares"]
    check_judge_prompt(judge_prompt)
    sealed = Path(ds.sealed)
    if not sealed.is_dir():
        sealed.mkdir(parents=True, mode=0o700)
    seen: set[str] = set()
    counts = {s: 0 for s in SPLITS}
    assignment: dict[str, str] = {}

    def write(name: str, text: str) -> None:
        f = sealed / name
        fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)

    lines = []
    for q in queries:
        qid = str(q["query_id"])
        if qid in seen:
            raise DatasetError(f"query id {qid} appears twice")
        seen.add(qid)
        s = split_of(qid, salt, shares)
        assignment[qid] = s
        counts[s] += 1
        lines.append(json.dumps({"id": qid, "text": str(q["query"]), "answer": str(q["answer"]),
                                 "stratum": str(q.get("stratum") or ""),          # the dataset's difficulty label, when it has one
                                 "n_evidence_docs": len(q.get("evidence_docs") or []), "n_gold_docs": len(q.get("gold_docs") or [])},
                                ensure_ascii=False))
    write("questions.jsonl", "\n".join(lines) + "\n")
    write("splits.json", json.dumps({"rule": "sha256('<salt>:<query_id>') / 2^256 against the cumulative shares, in the order evolve, dev, test",
                                     "salt": salt, "shares": shares, "counts": counts, "assignment": assignment}, indent=1))
    write("judge_prompt.txt", judge_prompt)
    write("source.json", json.dumps({**(source or {}), "judge_prompt_sha256": hashlib.sha256(judge_prompt.encode("utf-8")).hexdigest(),
                                     "sealed": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1))
    return counts


# ---------------------------------------------------------------------------------------------- reading the sealed record

def _log(ds: Dataset, row: dict[str, Any]) -> None:
    with (Path(ds.sealed) / "access_log.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pid": os.getpid(), **row}) + "\n")


def _questions(ds: Dataset) -> dict[str, dict[str, Any]]:
    f = Path(ds.sealed) / "questions.jsonl"
    if not f.is_file():
        raise DatasetError(f"{f}: the dataset is not prepared")
    return {q["id"]: q for q in (json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip())}


def split_ids(ds: Dataset, split: str, *, allow_test: bool = False, purpose: str = "") -> list[str]:
    """The ids of a split, in a fixed order. The test set is read only on ``allow_test`` and every read is logged
    (an evolution never passes it: the test set is not run and not read while one is going on)."""
    if split not in SPLITS:
        raise DatasetError(f"{split!r} is not a split ({', '.join(SPLITS)})")
    if split == "test" and not allow_test:
        raise DatasetError("the test set is not read without allow_test (and never during an evolution)")
    a = json.loads((Path(ds.sealed) / "splits.json").read_text(encoding="utf-8"))
    if split == "test":
        _log(ds, {"event": "test_set_read", "purpose": purpose})
    return sorted((q for q, s in a["assignment"].items() if s == split), key=lambda q: _h(a["salt"], "order", q))


def question_texts(ds: Dataset, ids: list[str]) -> list[dict[str, str]]:
    """What a session is given: id and text. Never the answer."""
    qs = _questions(ds)
    return [{"id": i, "text": qs[i]["text"]} for i in ids]


def strata(ds: Dataset, ids: list[str]) -> dict[str, str]:
    qs = _questions(ds)
    return {i: qs[i].get("stratum") or "" for i in ids}


def answers(ds: Dataset, ids: list[str]) -> dict[str, dict[str, str]]:
    """Sealed side only (the judge): {id: {"text", "answer"}}."""
    qs = _questions(ds)
    return {i: {"text": qs[i]["text"], "answer": qs[i]["answer"]} for i in ids}


def judge_prompt(ds: Dataset) -> str:
    return (Path(ds.sealed) / "judge_prompt.txt").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------- chains (2.4b)

def build_chains(ds: Dataset, split: str, n: int, *, allow_test: bool = False, salt: str | None = None) -> Path:
    """Chains of ``n`` questions of a split, each in two orders ("a" and its shuffle "b": the same questions, so
    that a late position can be told from a hard question). Written to the sealed record."""
    salt = salt or config()["adapter"]["chain_salt"]
    ids = sorted(split_ids(ds, split, allow_test=allow_test, purpose="build_chains"), key=lambda q: _h(salt, "group", q))
    chains = []
    for g in range(len(ids) // n):
        a = ids[g * n:(g + 1) * n]
        b = sorted(a, key=lambda q: _h(salt, "shuffle", str(g), q))
        if b == a and n > 1:
            b = a[1:] + a[:1]
        chains.append({"chain": f"{split}-n{n}-{g:03d}", "a": a, "b": b})
    f = Path(ds.sealed) / f"chains-{split}-n{n}.json"
    fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump({"rule": "ids of the split ordered by sha256('<salt>:group:<id>'), cut into groups of n (the remainder is left out); "
                           "order b: the group ordered by sha256('<salt>:shuffle:<group>:<id>')", "salt": salt, "split": split,
                   "n": n, "left_out": len(ids) % n, "chains": chains}, fh, indent=1)
    return f


def chains(ds: Dataset, split: str, n: int, *, allow_test: bool = False) -> list[dict[str, Any]]:
    if split == "test" and not allow_test:
        raise DatasetError("the test set is not read without allow_test")
    f = Path(ds.sealed) / f"chains-{split}-n{n}.json"
    if not f.is_file():
        raise DatasetError(f"{f}: build the chains first")
    return json.loads(f.read_text(encoding="utf-8"))["chains"]
