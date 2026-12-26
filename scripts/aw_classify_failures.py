#!/usr/bin/env python3
"""Put every failed AgentWorld baseline run in one failure class (docs/AGENTWORLD.md §7.1). Spends tokens (user
allowance 2026-12-26: at most 2M for classification). Starts no agent and no game server.

Input to the classifier per run: the task definition the agents themselves were given (evolution tasks only), each
agent's end reason, and the action log (round, agent, call, result) parsed by ``scripts/aw_analyze.py``. No checker,
checker message or test task is read. One call per run, temperature 0; the reply must be JSON with a class, the
rounds it rests on, and one sentence. Results in ``outputs/aw_analysis/failures.jsonl``; token use in
``failures_usage.json``. A run already classified is not sent again.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "aw_analysis"
MODEL = "claude-sonnet-5-5"
CAP = 2_000_000
CLASSES = {
    "impossible": "做不成：完成目标所需的能力或材料，团队里没有人有、也没有办法得到（由题目设置或游戏规则决定，与智能体怎么做无关）。"
                  "不通信组里转交与聊天不可用；若目标必须靠队友之间转交才能完成，记为这一类。",
    "coordination": "协调出错：材料交给了错的人或没交、重复劳动、互相等待、消息里的信息错误或被忽略，导致本可完成的目标没完成。",
    "premature": "过早宣布完成或放弃：目标仍可完成（材料或能力可以得到、剩余步数够用），但智能体调用 complete 宣布完成或放弃。",
    "exhausted": "步数或轮数用尽：智能体一直在推进，但用完了动作步数或轮数上限。",
    "other": "其他：例如战斗、移动、工具用法上反复失败为主因，或无法归入以上四类。",
}
SYSTEM = ("You analyse logs of a multi-agent game task that FAILED. Put the run in exactly one class and cite the "
          "rounds your decision rests on. Classes:\n" + "\n".join(f"- {k}: {v}" for k, v in CLASSES.items()) +
          "\nIf several apply, choose the one that, if fixed, would most likely have changed the outcome. Judge only "
          "from the task definition and the log. Reply with JSON only: {\"class\": <one of " +
          ", ".join(CLASSES) + ">, \"rounds\": [<round numbers>], \"evidence\": \"<one or two sentences, in "
          "Chinese, quoting the decisive actions or results>\"}")
LOCK = threading.Lock()
SPENT = {"prompt": 0, "completion": 0, "replies": 0}  # every reply, parsed or not


def digest(run: dict, acts: list[dict], tdef: dict) -> str:
    agents = {k: {x: tdef[k].get(x) for x in ("username", "skill_levels", "inventory_items", "equipped_items")}
              for k in tdef if k.startswith("agent_")}
    head = {"objective": tdef.get("objectives"), "task": tdef.get("task"), "max_action_steps": tdef.get("max_action_steps"),
            "agents": agents, "group": {"none": "broadcast chat, no context management",
                                        "pi0": "broadcast chat", "pi0_nocomm": "NO communication: chat and "
                                        "transfer_items unavailable, other players hidden",
                                        "pi0_verify": "broadcast chat; an agent's first complete is answered with its own "
                                        "inventory and the objective (a [COMPLETION CHECK] result), its second complete "
                                        "ends it",
                                        "e12": "broadcast chat; the team's coordination rules under evolution may stop a "
                                        "complete (a [COMPLETION CHECK] result), forward excerpts between teammates and add "
                                        "notes"}.get(run["group"], "broadcast chat"),
            "rounds_played": run["rounds"], "end_reason_per_agent": run["ends"],
            "partial_success_fraction": run["psr"]}
    lines = [f"R{a['round']} {a['agent']}: {a['call']} -> {a['result'][:180]}" for a in acts]
    return "TASK\n" + json.dumps(head, ensure_ascii=False) + "\n\nLOG\n" + "\n".join(lines)


def ask(text: str) -> tuple[dict, int, int]:
    body = {"model": MODEL, "temperature": 0, "max_tokens": 4000,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]}
    req = urllib.request.Request(os.environ["OPENAI_BASE_URL"].rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]})
    last = None
    for _ in range(4):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.loads(r.read())
            with LOCK:
                SPENT["prompt"] += d.get("usage", {}).get("prompt_tokens", 0)
                SPENT["completion"] += d.get("usage", {}).get("completion_tokens", 0)
                SPENT["replies"] += 1
            txt = d["choices"][0]["message"]["content"].strip()
            txt = txt[txt.find("{"): txt.rfind("}") + 1]
            u = d.get("usage", {})
            return json.loads(txt), u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
        except Exception as e:  # noqa: BLE001 - retried, then reported
            last = e
    raise RuntimeError(f"classification failed: {last}")


def main() -> int:
    batch = sys.argv[1] if len(sys.argv) > 1 else "aw-baseline"  # aw-verify added 2026-12-26 (§8.2)
    runs = [r for r in json.loads((OUT / "runs.json").read_text()) if r["batch"] == batch and not r["success"]]
    acts: dict[str, list[dict]] = {}
    for line in open(OUT / "actions.jsonl"):
        a = json.loads(line)
        acts.setdefault(a["run"], []).append(a)
    path = OUT / "failures.jsonl"
    done = {json.loads(l)["run"] for l in open(path)} if path.exists() else set()
    usage_path = OUT / "failures_usage.json"
    usage = json.loads(usage_path.read_text()) if usage_path.exists() else {"prompt": 0, "completion": 0, "calls": 0}

    def one(run: dict) -> None:
        if usage.get("all_replies_tokens", 0) + SPENT["prompt"] + SPENT["completion"] > CAP:
            raise SystemExit("classification allowance used up")
        d = ROOT / "outputs/aw_records" / batch / run["run"]
        tdef = json.loads((d / "trajectory.json").read_text())["task_definition"]
        res, pi, po = ask(digest(run, acts[run["run"]], tdef))
        if res.get("class") not in CLASSES:
            raise RuntimeError(f"bad class for {run['run']}: {res}")
        with LOCK:
            usage["prompt"] += pi
            usage["completion"] += po
            usage["calls"] += 1
            with open(path, "a") as f:
                f.write(json.dumps({"run": run["run"], "task": run["task"], "group": run["group"], "rep": run["rep"],
                                    **res}, ensure_ascii=False) + "\n")
            usage_path.write_text(json.dumps(usage))
    todo = [r for r in runs if r["run"] not in done]
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, todo))
    usage["all_replies_tokens"] = usage.get("all_replies_tokens", 0) + SPENT["prompt"] + SPENT["completion"]
    usage_path.write_text(json.dumps(usage))
    print(json.dumps({"failed_runs": len(runs), "classified_now": len(todo), "all_replies_this_call": SPENT, **usage}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
