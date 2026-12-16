#!/usr/bin/env python3
"""What a combination of e10 did, per task and limit, and per run the branches its functions took (user decision
2026-12-16: every report puts "the way actually used" beside results of different budgets). Reads the state; no quota.

    python scripts/cb_e10_report.py --out /root/projects/survival-test/outputs/cb_evo/e10 [--combo g01] [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from survival import cb_evolve as EVO  # noqa: E402
from survival import cb_e10 as E10  # noqa: E402


def way(run: dict, lines: dict[str, list[str]]) -> str:
    """The way a run actually went: compactions, handoffs, and the branches of its functions that ran (with calls)."""
    n = run["note"]
    parts = [f"折叠 {n['compactions']}", f"交接 {n['handoffs']}"]
    took = []
    for fn, marks in sorted((run.get("branches") or {}).items()):
        for m, k in sorted(marks.items(), key=lambda x: (int(x[0].split(":")[0]), x[0])):
            if k:
                ln = int(m.split(":")[0])
                src = lines.get(fn, [])
                txt = src[ln - 1].strip()[:60] if 0 < ln <= len(src) else ""
                took.append(f"{fn} 第{ln}行 {m.split(':')[2]}（{txt}）×{k}")
    return "；".join(parts) + ("；分支：" + "，".join(took) if took else "；分支：无")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--combo", default="")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    st = json.loads((out / "state.json").read_text())
    s = st["settings"]
    sel, _ = E10.task_specs(s, st.get("C") or None)
    cids = [a.combo] if a.combo else [c for c in st["combos"] if c != "c0"]
    rows = []
    for cid in cids:
        combo = st["combos"][cid]
        src = EVO.current_functions({d: (out / "combos" / cid / d / "SKILL.md").read_text(encoding="utf-8") for d in E10.DOCS}, E10.FUNCTIONS)
        lines = {fn: t.splitlines() for fn, t in src.items()}
        for t, x in sel.items():
            for i, seed in enumerate(x["seeds"]):
                for j, r in enumerate(combo["runs"].get(f"{x['level']}:{seed}", [])):
                    C = (st.get("C") or {}).get(x["item"], {}).get(str(seed))
                    rows.append({"combo": cid, "task": t, "kind": x["kind"], "limit": x["tier"], "label": f"{t}-I{i + 1}-R{j + 1}", "score": round(r["reward"], 3),
                                 "cost": r["cost"], "cost_over_C": round(r["cost"] / C, 3) if C and r.get("cost") is not None else None,
                                 "delivered": f"{r['note']['operations_delivered']}/{r['note']['operations_delivered'] + r['note']['operations_not_delivered']}",
                                 "files": [r["note"].get("file_write_commands"), r["note"].get("file_look_commands"), r["note"].get("file_looks_without_result")],
                                 "way": way(r, lines)})
    if a.json:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
        return 0
    print("| 组合 | 运行 | 种类 | 档 | 得分 | 成本 | 成本/C | 送达 | 写/查/查无 | 实际用的办法 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['combo']} | {r['label']} | {r['kind']} | {r['limit']} | {r['score']} | {r['cost']} | {r['cost_over_C']} | {r['delivered']} | "
              f"{'/'.join(str(v) for v in r['files'])} | {r['way']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
