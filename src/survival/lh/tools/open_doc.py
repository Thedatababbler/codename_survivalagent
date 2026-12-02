"""`open <docid> [part]`: one part of a document of the local index. Standard library only; reads one file.

    python3 -I open_doc.py <index.sqlite> <part_chars> <docid> [part]
"""
import sqlite3
import sys


def main(argv):
    if len(argv) < 4:
        print("usage: open <docid> [part]")
        return 2
    db, size, docid = argv[1], int(argv[2]), argv[3]
    try:
        part = int(argv[4]) if len(argv) > 4 else 1
    except ValueError:
        print("open: the part is a number")
        return 2
    con = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
    row = con.execute("select text from docs where docid = ?", (docid,)).fetchone()
    if row is None:
        print(f"open: no document {docid}")
        return 1
    text = row[0]
    n = max(1, -(-len(text) // size))
    if not 1 <= part <= n:
        print(f"open: document {docid} has parts 1 to {n}")
        return 1
    print(f"[doc {docid}] part {part}/{n}")
    print(text[(part - 1) * size: part * size])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
