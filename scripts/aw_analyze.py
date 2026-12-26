#!/usr/bin/env python3
"""Read-only analysis of the AgentWorld smoke and baseline runs (user instruction 2026-12-26, docs/AGENTWORLD.md §7).

Starts no agent and no game server. Reads only ``outputs/aw_records/aw-{smoke,baseline,verify}/*`` (evolution tasks only; the
test split is never opened). For every action it parses the runner log (round, agent, tool, arguments, result text),
lines it up with the relay's call record of the same agent (cost), sizes the observation the agent saw that turn, and
puts the action in one of four kinds by fixed rules:

* ``complete``  - the ``complete`` tool;
* ``chat``      - the ``chat`` tool;
* ``idle``      - ``sleep``; a tool whose result says it failed; a move that left the agent where it was; a tool name the
                  game does not know; the same call repeated right after it failed;
* ``progress``  - every other action that the game carried out (a proxy: "carried out", not "needed for the goal").

Writes ``outputs/aw_analysis/actions.jsonl`` (one row per action), ``runs.json`` (per run: end reason of each agent,
digest for the failure classification) and ``summary.json``.
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import aw_measure_obs as OBS  # noqa: E402  (format_observation, ntok: the observation as the agent saw it)

REC = ROOT / "outputs" / "aw_records"
OUT = ROOT / "outputs" / "aw_analysis"
KNOWN = {"sleep", "attack_entity", "harvest_resource", "move_character", "craft_item", "chat", "complete",
         "transfer_items", "equip_item", "enter_portal"}
FAIL = re.compile(r"(error|fail|cannot|can't|could not|couldn't|unable|not enough|missing|invalid|unknown|no such|"
                  r"not found|too far|out of range|don't have|do not have|requires?|insufficient|not possible|❌|⚠)",
                  re.I)
POS = re.compile(r"📍\((-?\d+),(-?\d+)\)")
ROUND = re.compile(r"^🔄 ROUND (\d+)")
WHO = re.compile(r"^\s+🤖 (agent_\d+) executing")
CALL = re.compile(r"^\s+🔧 Tool call: (.*)$")
RES = re.compile(r"^\s+✅ Result: (.*)$")
END = re.compile(r"^\s+(agent_\d+): (\w+)\s*$")
WHY = re.compile(r"^\s+Completion: (.*)$")


def parse_log(path: Path) -> tuple[list[dict], dict[str, str]]:
    acts: list[dict] = []
    ends: dict[str, str] = {}
    rnd, who, cur, last_end = 0, None, None, None
    for line in path.read_text(errors="replace").splitlines():
        m = ROUND.match(line)
        if m:
            rnd = int(m.group(1))
            continue
        m = WHO.match(line)
        if m:
            who, cur = m.group(1), None
            continue
        m = CALL.match(line)
        if m and who:
            cur = {"round": rnd, "agent": who, "call": m.group(1), "result": ""}
            acts.append(cur)
            continue
        m = RES.match(line)
        if m and cur is not None and not cur["result"]:
            cur["result"] = m.group(1)
            continue
        m = END.match(line)
        if m:
            last_end = m.group(1)
            continue
        m = WHY.match(line)
        if m and last_end:
            ends[last_end] = m.group(1)
            last_end = None
    return acts, ends


def kind(tool: str, act: dict, prev: dict | None, moved: bool | None) -> tuple[str, str]:
    if tool == "complete":
        return "complete", "complete"
    if tool == "chat":
        return "chat", "chat"
    if tool not in KNOWN:
        return "idle", "unknown tool"
    if tool == "sleep":
        return "idle", "sleep"
    if FAIL.search(act["result"] or "") and not act["result"].lower().startswith("successfully"):
        return "idle", "failed"
    if tool == "move_character" and moved is False:
        return "idle", "did not move"
    if prev and prev["call"] == act["call"] and prev.get("why") in ("failed", "did not move", "repeat after failure"):
        return "idle", "repeat after failure"
    return "progress", "carried out"


def one_run(d: Path) -> tuple[dict, list[dict]]:
    res = json.loads((d / "result.json").read_text())
    traj = json.loads((d / "trajectory.json").read_text())
    tdef = traj["task_definition"]
    names = {k: tdef[k]["username"] for k in tdef if k.startswith("agent_")}
    acts, ends = parse_log(d / "runner.log")
    # trajectory actions in order per agent: position at the time and the observation the agent saw
    tacts: dict[str, list[dict]] = defaultdict(list)
    for r in traj["rounds"]:
        for a in r["actions"]:
            tacts[a["agent_name"]].append(a)
    calls: dict[str, list[dict]] = defaultdict(list)
    for line in (d / "calls.jsonl").read_text().splitlines():
        c = json.loads(line)
        if c.get("kind") == "executor":
            calls[c["agent"]].append(c)
    rows: list[dict] = []
    seen: dict[str, int] = defaultdict(int)
    prev: dict[str, dict] = {}
    mismatch = 0
    for a in acts:
        ag = a["agent"]
        i = seen[ag]
        seen[ag] += 1
        tool = a["call"].split("(")[0].strip()
        ta = tacts[ag][i] if i < len(tacts[ag]) else None
        nxt = tacts[ag][i + 1] if i + 1 < len(tacts[ag]) else None
        moved = None
        if tool == "move_character" and ta and nxt:
            p0, p1 = POS.search(ta.get("status", "")), POS.search(nxt.get("status", ""))
            if p0 and p1:
                moved = p0.groups() != p1.groups()
        c = calls[names.get(ag, ag)][i] if i < len(calls[names.get(ag, ag)]) else None
        if c and c.get("tool") != tool and not (c.get("tool") or "").endswith(tool):
            mismatch += 1
        obs_tok = None
        if ta and isinstance(ta.get("observation"), dict):
            obs_tok = OBS.ntok(OBS.format_observation(ta["observation"]))
        k, why = kind(tool, a, prev.get(ag), moved)
        row = {"run": res["run"], "task": res["task"], "group": res["group"], "rep": res["rep"],
               "round": a["round"], "agent": ag, "role": names.get(ag, ag), "tool": tool,
               "call": a["call"][:240], "result": (a["result"] or "")[:240], "kind": k, "why": why,
               "units": c["units"] if c else 0, "n_in": c["n_in"] if c else 0, "obs_tokens": obs_tok}
        rows.append(row)
        prev[ag] = row
    extra_calls = sum(max(0, len(v) - seen.get({n: a for a, n in names.items()}.get(k, k), 0)) for k, v in calls.items())
    run = {"run": res["run"], "task": res["task"], "group": res["group"], "rep": res["rep"],
           "success": res.get("success"), "psr": res.get("psr"), "rounds": res.get("rounds"),
           "max_action_steps": tdef.get("max_action_steps"), "roles": names, "ends": ends,
           "actions": len(rows), "calls": sum(len(v) for v in calls.values()), "extra_calls": extra_calls,
           "tool_mismatch": mismatch, "units": sum(c["units"] for v in calls.values() for c in v)}
    return run, rows


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    runs, rows = [], []
    for batch in ("aw-smoke", "aw-baseline", "aw-verify"):  # aw-verify added 2026-12-26 (§8.2)
        for d in sorted((REC / batch).iterdir()):
            r, a = one_run(d)
            r["batch"] = batch
            runs.append(r)
            rows += a
    with open(OUT / "actions.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT / "runs.json").write_text(json.dumps(runs, indent=1, ensure_ascii=False))
    print(json.dumps({"runs": len(runs), "actions": len(rows),
                      "tool_mismatch": sum(r["tool_mismatch"] for r in runs),
                      "calls_without_action": sum(r["extra_calls"] for r in runs),
                      "cost_covered": round(sum(x["units"] for x in rows) / sum(r["units"] for r in runs), 4)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
