#!/usr/bin/env python3
"""Prepare a dataset for the local stack: the keyword index, the sealed questions, the split, the chains.
Spends nothing; talks to no model and no network.

    # BrowseComp-Plus, from the upstream's own files (docs/LOCAL_BRINGUP.md):
    uv run python scripts/bcp_prepare.py --corpus <corpus dir or file> --queries <browsecomp_plus_decrypted.jsonl> \
        --judge-prompt-from <upstream checkout> [--chains dev:8 --chains evolve:8]

    # the made-up fixture (positive controls):
    uv run python scripts/bcp_prepare.py --fixture --sealed <dir> --corpus-out <dir>

``--corpus``: ``.jsonl`` / ``.parquet`` files with docid, text, url. ``--queries``: what the upstream's
``decrypt_dataset.py`` writes (query_id, query, answer, ...). The paths of the index and of the sealed directory are
the site configuration's unless given. Prints counts only.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from survival.lh import bcp as BCP  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "bcp_mini"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus")
    ap.add_argument("--queries")
    ap.add_argument("--judge-prompt-from", help="the upstream checkout (its judge prompt is read, not run)")
    ap.add_argument("--judge-prompt-file")
    ap.add_argument("--fixture", action="store_true")
    ap.add_argument("--sealed")
    ap.add_argument("--corpus-out")
    ap.add_argument("--chains", action="append", default=[], help="split:n (repeatable); the test set needs --allow-test")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--skip-index", action="store_true")
    a = ap.parse_args()
    d = BCP.default() if not (a.sealed or a.corpus_out) else None
    ds = BCP.Dataset(Path(a.sealed) if a.sealed else d.sealed, Path(a.corpus_out) if a.corpus_out else d.corpus) if (a.sealed and a.corpus_out) or d is None else d
    source: dict = {"fixture": bool(a.fixture)}
    if a.fixture:
        corpus, queries, prompt = FIXTURE / "corpus.jsonl", FIXTURE / "queries.jsonl", (FIXTURE / "judge_prompt.txt").read_text(encoding="utf-8")
        salt, shares = "fixture-split", {"evolve": 0.4, "dev": 0.3, "test": 0.3}
    else:
        if not (a.corpus and a.queries and (a.judge_prompt_from or a.judge_prompt_file)):
            ap.error("give --corpus, --queries and --judge-prompt-from (or --judge-prompt-file), or --fixture")
        corpus, queries = Path(a.corpus), Path(a.queries)
        if a.judge_prompt_from:
            prompt = BCP.judge_prompt_from_checkout(Path(a.judge_prompt_from))
            head = subprocess.run(["git", "-C", a.judge_prompt_from, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
            pinned = BCP.config()["upstream"]["commit"]
            if head != pinned:
                raise SystemExit(f"the upstream checkout is at {head[:12] or '?'}, not at the pinned {pinned[:12]}; stop and report")
            source["upstream_commit"] = head
        else:
            prompt = Path(a.judge_prompt_file).read_text(encoding="utf-8")
        salt = shares = None
    n_docs = None
    if not a.skip_index:
        n_docs = BCP.build_index(BCP.read_rows(corpus), ds.corpus)
    counts = BCP.seal(BCP.read_rows(queries), prompt, ds, salt=salt, shares=shares, source=source)
    built = []
    for spec in a.chains:
        split, _, n = spec.partition(":")
        f = BCP.build_chains(ds, split, int(n), allow_test=a.allow_test)
        built.append({"split": split, "n": int(n), "chains": len(json.loads(f.read_text())["chains"])})
    print(json.dumps({"documents": n_docs, "questions": sum(counts.values()), "split_sizes": counts, "chains": built}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
