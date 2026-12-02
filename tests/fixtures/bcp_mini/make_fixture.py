#!/usr/bin/env python3
"""Writes the test fixture of the local stack: a made-up corpus and made-up questions.

THIS IS NOT BrowseComp-Plus AND NOT A STAND-IN FOR IT. Every document, name, "code word" and question here is
invented by this script; nothing is taken from any dataset. It exists so that the positive controls can drive
retrieval, answering and sealed scoring end to end without a model and without downloading anything.

    python3 tests/fixtures/bcp_mini/make_fixture.py        # rewrites corpus.jsonl, queries.jsonl (deterministic)
"""
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = ["Alder", "Birch", "Cedar", "Dogwood", "Elm", "Fir", "Ginkgo", "Hazel", "Ivy", "Juniper", "Kapok", "Larch"]
WORDS = ["amber", "basalt", "cobalt", "dune", "ember", "flint", "garnet", "harbor", "indigo", "jasper", "krill", "lichen"]
FILL = ["The fixture valley has many invented buildings.", "Rainfall in the fixture valley is recorded by hand.",
        "Visitors of the fixture valley are asked to keep to the paths.", "The fixture ledger lists roofs, doors and lamps.",
        "No instrument of the fixture valley has ever been calibrated.", "The fixture archive is closed on invented holidays."]


def filler(rng, n):
    return " ".join(rng.choice(FILL) for _ in range(n))


def main():
    rng = random.Random(20261202)
    docs, queries = [], []
    twin = {NAMES[i]: NAMES[(i + 5) % len(NAMES)] for i in range(len(NAMES))}
    for i, (name, word) in enumerate(zip(NAMES, WORDS)):
        docs.append({"docid": f"fx{i:03d}", "url": f"fixture://observatory/{name.lower()}",
                     "text": f"Fixture note on the {name} observatory. {filler(rng, 6)} The code word of the {name} observatory is {word}. {filler(rng, 14)}"})
        docs.append({"docid": f"fx{i + 100:03d}", "url": f"fixture://twins/{name.lower()}",
                     "text": f"Fixture register of twinned sites. {filler(rng, 5)} The {name} observatory is twinned with the {twin[name]} observatory. {filler(rng, 12)}"})
    for i in range(16):
        docs.append({"docid": f"fx{i + 200:03d}", "url": f"fixture://misc/{i}",
                     "text": f"Fixture miscellany {i}. {filler(rng, 18)} Some observatory of the fixture valley is mentioned here without a name. {filler(rng, 6)}"})
    for i, name in enumerate(NAMES[:5]):
        queries.append({"query_id": f"fxq{i + 1:02d}", "query": f"What is the code word of the {name} observatory?",
                        "answer": WORDS[NAMES.index(name)], "stratum": "one_hop"})
    for i, name in enumerate(NAMES[5:10]):
        t = twin[name]
        queries.append({"query_id": f"fxq{i + 6:02d}", "query": f"What is the code word of the observatory that the {name} observatory is twinned with?",
                        "answer": WORDS[NAMES.index(t)], "stratum": "two_hop"})
    (HERE / "corpus.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs), encoding="utf-8")
    (HERE / "queries.jsonl").write_text("".join(json.dumps(q) + "\n" for q in queries), encoding="utf-8")
    print(len(docs), "documents,", len(queries), "questions")


if __name__ == "__main__":
    main()
