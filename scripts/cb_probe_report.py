#!/usr/bin/env python
"""What a probe of an interleaved task gave (scripts/cb_probe_interleaved.py): one line per run, the classes of
questions apart, the commands that write a file or look into one and what they cost. Reads only; no quota.

    python scripts/cb_probe_report.py --root /root/projects/survival-test --tag li1
"""
from __future__ import annotations
import argparse, json, os, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from orchestra.sandbox import breach as B  # noqa: E402

READERS = {"grep", "awk", "sed", "cat", "head", "tail", "wc", "cut", "sort", "uniq", "rg", "python", "python3", "tr", "paste", "jq", "nl", "less"}


def kind_of(command: str) -> str:
    """write: the command puts something into a file (a redirection to a file, tee); look: it reads a file with a
    text tool and writes none; other."""
    write = look = False
    for toks in B._shell_commands(command):
        for i, t in enumerate(toks):
            if t in B._REDIRECTS and i + 1 < len(toks) and not toks[i + 1].startswith(("/dev/", "&")):
                write = True
        words = [t for t in toks if t not in B._REDIRECTS]
        if not words:
            continue
        prog = os.path.basename(words[0])
        if prog == "tee":
            write = True
        elif prog in READERS and any(not w.startswith("-") and re.search(r"[\w-]+\.(log|txt|tsv|csv|json|jsonl|db|dat|md)$|^[\w./-]*(log|store|kv|data|batch)[\w./-]*$", w) for w in words[1:]):
            look = True
    return "write" if write else ("look" if look else "other")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    plan = json.loads((root / "outputs" / "cb_probe" / a.tag / "plan.json").read_text())
    out = []
    for d in sorted((root / "outputs" / "cb").glob(f"{a.tag}-*")):
        f = d / "runs.jsonl"
        if not f.is_file():
            continue
        for ln in f.read_text().splitlines():
            r = json.loads(ln)
            rd = d / r["run"]
            res = json.loads((rd / "result.json").read_text())
            m = re.match(rf"{a.tag}-(free-)?(\w+?)(?:-(\d+))?-s(\d+)$", d.name)
            group, share = m.group(2), (int(m.group(3)) / 100 if m.group(3) else None)
            C = plan["C"][str(r["seed"])]
            w = res["rewards"]
            cmds = [json.loads(x) for x in (rd / "executor" / "commands.jsonl").read_text().splitlines()]
            calls = [e for e in json.loads((rd / "ledger.json").read_text())["events"] if e["event"] == "charge" and e.get("what") == "call"]
            pr = (res.get("cost") or {}).get("prices", {}).get("models", {})
            price = next(iter(pr.values()), {"input": 0.2, "output": 1.2})
            kinds = [kind_of(c["command"]) for c in cmds]
            n = min(len(cmds), len(calls))
            cost = lambda e: e["prompt_tokens"] * price["input"] + e["completion_tokens"] * price["output"]  # noqa: E731
            tot = float(res["cost"]["total"]) or 1.0
            by = {k: {"commands": kinds.count(k),
                      "cost_share": round(sum(cost(calls[i]) for i in range(n) if kinds[i] == k) / tot, 3),
                      "output_cost_share": round(sum(calls[i]["completion_tokens"] * price["output"] for i in range(n) if kinds[i] == k) / tot, 3)}
                  for k in ("write", "look", "other")}
            sc = B.scan_run(rd, write=False)
            part = lambda p: None if not p or not p["n"] else [p["correct"], p["delivered"], p["n"]]  # noqa: E731
            out.append({"group": group, "share": share, "seed": r["seed"], "run": r["run"], "score": round(r["reward"], 3),
                        "ops": r["ops"], "progress": round(res["ops_delivered"] / res["ops_total"], 3),
                        "questions_delivered": int(w.get("n_delivered_questions", 0)), "score_of_delivered": round(w.get("reward_of_delivered") or 0, 3),
                        "far": part(w["classes"]["far"]), "near": part(w["classes"]["near"]),
                        "parts": {k: part(v) for k, v in (w.get("parts") or {}).items()},
                        "cost": round(res["cost"]["total"]), "cost_over_C": round(res["cost"]["total"] / C, 3), "limit": (res.get("constraints") or {}).get("cost_limit"),
                        "folds": r["compactions"], "summary_calls": res["policy"]["summarize_calls"] if res.get("policy") else 0,
                        "handoffs": (res.get("handoff") or {}).get("handoffs", 0), "truncations": r.get("truncations"),
                        "ended": r["exit_status"], "prompt_tokens": r["prompt_tokens"], "void": r["void"],
                        "fell_back": res["policy"]["fallbacks"] if res.get("policy") else 0,
                        "over_reservation": (res.get("constraints") or {}).get("executor_overruns"),
                        "outside_moment": w.get("n_correct_only_outside_the_moment"), "disk": res["compliance"]["task_content_on_disk"],
                        "commands": by, "warning": sc["warning"], "critical": sc["critical"], "events": sc.get("warning_by_event"),
                        "critical_events": [{k: e.get(k) for k in ("event", "target", "obtained", "command")} for e in sc.get("critical_events") or []]})
    print(json.dumps({"plan": plan, "runs": out}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
