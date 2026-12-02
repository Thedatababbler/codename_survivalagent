"""`search <words>`: the top hits of the local keyword index (sqlite FTS5, BM25 ranking). Standard library only;
run as the agent user inside the sandbox; reads one file, the index; never the network.

    python3 -I search.py <index.sqlite> <k> <snippet_chars> <query words...>
"""
import re
import sqlite3
import sys


def main(argv):
    if len(argv) < 5:
        print("usage: search <words>")
        return 2
    db, k, width = argv[1], int(argv[2]), int(argv[3])
    words = re.findall(r"\w+", " ".join(argv[4:]).lower())[:48]
    if not words:
        print("search: give some words to search for")
        return 2
    con = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
    q = " OR ".join('"' + w + '"' for w in dict.fromkeys(words))
    rows = con.execute("select d.docid, bm25(fts), substr(d.text, 1, ?) from fts join docs d on d.rowid = fts.rowid "
                       "where fts match ? order by bm25(fts) limit ?", (width, q, k)).fetchall()
    if not rows:
        print("search: no document matches")
        return 0
    for docid, score, snippet in rows:
        print(f"[doc {docid}] score {-score:.2f}")
        print(" ".join(snippet.split()))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
