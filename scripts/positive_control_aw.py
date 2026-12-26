#!/usr/bin/env python3
"""Positive control of the AgentWorld harness (no model is called; user decision 2026-12-25; docs/AGENTWORLD.md §5).

A scripted model service stands in for the proxy. Each check runs the whole chain: the run's game server in its
sandbox, the upstream runner with our adapter in its sandbox as the agent user, the relay, the sealed checker.

 1. none: three agents chat once each, sleep, and complete; the run ends normally; every chat goes through the
    router and every agent's system prompt shows the others' messages (broadcast = upstream); the relay's cost book
    equals the sum of its call records; the early-stop check at round 6 answered "go on" and its message is only in
    the sealed record, not in anything the runner wrote;
 2. pi0_nocomm: the chat and transfer tools are not offered; no chat reaches the router;
 3. pi0 with a small window: pi_0's compaction runs (a summary call is made and booked; the context is rewritten
    with the summary note) and the run goes on;
 4. none with a window smaller than the first call: no call is made, every agent stops ("over_window"), the run ends;
 5. a cost limit smaller than one call: no call is made, every turn is skipped, the run ends ("cost limit");
 6. the runner's sandbox: the runner's policy cannot read the sealed split or the clone, cannot connect to the
    proxy's port, and can connect to its relay's port (control).
 7. the runtime matches the lock (configs/agentworld_lock.json).
 8. pi0_verify (2026-12-26): each agent's first complete is answered with the check text (its own inventory from its
    own observation and the task's objective text), once per agent; the next complete ends it; the check turn is not
    an action step; the text holds no other agent's items and no checker wording; the relay noted 3 interceptions;
 9. pi0_chatoff: chat not offered, transfer offered, no chat at the router, the task prompt says chat is off, other
    players still in the observation;
10. every call's full input is saved (inputs.jsonl.gz: one row per executor call, the system prompt carries the
    radius-64 observation, the tool list stored once per agent).
11. e12 (2026-12-26), the team's three functions in their sandboxed process: ``on_complete`` stops each agent's first
    complete with a text built from its own state (its items, the objective), the second ends it; the stopped turn
    is no action step; ``connect`` forwards a verbatim excerpt of the agent's own observation to the next teammate:
    each link recorded (from, to, tokens), delivered with the receiver's next call, its tokens in that call's input;
    ``remind_turn``'s text reaches the model in that call only; the relay's record holds the functions' branches;
12. e12, the checks: a link that is not a verbatim excerpt, a link to oneself, a text of the wrong type, and a
    function that tries to open a file all fall back to pi_0's value (recorded), and the run goes on; pi_0's three
    functions change nothing (no link, no reminder, complete ends at once).

    .venv/bin/python scripts/positive_control_aw.py
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orchestra.sandbox import policy as POL  # noqa: E402
from survival import aw_lock as LOCK  # noqa: E402
from survival import aw_relay as RELAY  # noqa: E402
from survival import aw_run as RUN  # noqa: E402

TASK = 9                  # an evolution task
MODEL = "claude-sonnet-5-5"
LONG = {"on": False}      # check 3: each reply carries a long text, so that the history itself outgrows pi_0's kept share
SEEN: list[dict] = []     # what the scripted model saw: per call, agent turn, tools offered, chat lines in the prompt
FAILS: list[str] = []


def ok(cond: bool, what: str) -> None:
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        msgs = req["messages"]
        tools = [t["function"]["name"] for t in req.get("tools") or []]
        if not tools:                                   # a summary call
            text = ("The agent has spent its turns waiting in place near its starting point and has sent one short "
                    "message to its team. Nothing has been gathered or crafted yet; the task is still open.")
            body = {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 40}}
        else:
            turn = sum(1 for m in msgs if m["role"] == "assistant")
            system = msgs[0]["content"]
            # the last tool result (e12 may add user messages after it: links, a note)
            tail = [m for m in msgs[next((i for i in range(len(msgs) - 1, -1, -1) if msgs[i]["role"] == "assistant"), 0):] if m.get("role") == "tool"]
            last = tail[-1] if tail else {}
            SEEN.append({"turn": turn, "tools": tools, "system": system, "last_tool": str(last.get("content", "")),
                         "user": "\n".join(str(m.get("content", "")) for m in msgs if m["role"] == "user"),
                         "notes": sum(1 for m in msgs if m["role"] == "user" and str(m.get("content", "")).startswith("[Context compacted"))})
            if turn == 0 and "chat" in tools:
                name, args = "chat", {"message": f"hello-{len(SEEN)} from a teammate"}
            elif turn < 6 and not SEEN[-1]["notes"]:     # after a compaction (check 3) the agent completes
                name, args = "sleep", {"seconds": 1}
            else:
                name, args = "complete", {"response": "done"}
            words = ("I keep my position and wait for the others; nothing has changed around me since the last turn. " * 25) if LONG["on"] else ""
            body = {"choices": [{"message": {"role": "assistant", "content": words,
                                             "tool_calls": [{"id": f"call_{len(SEEN)}", "type": "function",
                                                             "function": {"name": name, "arguments": json.dumps(args)}}]},
                                 "finish_reason": "tool_calls"}],
                    "usage": {"prompt_tokens": 5000, "completion_tokens": 20}}
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def fake_service() -> str:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}/v1"


def calls(res: dict) -> list[dict]:
    p = RUN.RECORDS / res["batch"] / res["run"] / "calls.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def one(base: str, group: str, cost: float = 1e9, window: int | None = None, team: dict | None = None) -> dict:
    SEEN.clear()
    old = RELAY.WINDOW
    if window:
        RELAY.WINDOW = window
    try:
        return RUN.run_one(batch="pc-aw", task=TASK, group=group, cost_limit=cost, rep=0, model=MODEL,
                           base_url=base, api_key="scripted", team_functions=team)
    finally:
        RELAY.WINDOW = old


E12_GOOD = {
    "on_complete": (
        "def on_complete(state):\n"
        "    if state['completes_stopped'] >= 1:\n"
        "        return None\n"
        "    held = ', '.join([i['key'] + ' x' + str(i['count']) for i in state['inventory']])\n"
        "    return 'Objective: ' + state['objective'] + ' Held: ' + held\n"),
    "connect": (
        "def connect(state):\n"
        "    me = state['me']\n"
        "    others = [c for c in state['team'] if c != me]\n"
        "    loc = state['observation'].get('location') or {}\n"
        "    text = '\"x\": ' + str(loc.get('x'))\n"
        "    return [{'to': others[0], 'text': text}] if loc else []\n"),
    "remind_turn": (
        "def remind_turn(state):\n"
        "    return 'TURN-NOTE ' + str(state['turn']) if state['turn'] % 2 == 1 else None\n"),
}
E12_BAD = {
    "on_complete": "def on_complete(state):\n    return 7\n",
    "connect": (
        "def connect(state):\n"
        "    me = state['me']\n"
        "    if state['turn'] == 1:\n"
        "        return [{'to': me, 'text': 'status'}]\n"
        "    return [{'to': [c for c in state['team'] if c != me][0], 'text': 'NOT-IN-THE-OBSERVATION-zzqq'}]\n"),
    "remind_turn": "def remind_turn(state):\n    return open('/etc/hostname').read()\n",
}


def e12_checks(base: str) -> None:
    import gzip

    from survival import aw_policy as AWP
    mark = AWP.CHECK_MARK
    r = one(base, "e12", team=E12_GOOD)
    rd = RUN.RECORDS / r["batch"] / r["run"]
    ev = [json.loads(x) for x in (rd / "events.jsonl").read_text().splitlines()] if (rd / "events.jsonl").exists() else []
    icp = [e for e in ev if e["event"] == "complete_intercepted"]
    seen_checks = [s["last_tool"] for s in SEEN if mark in s["last_tool"]]
    ok(len(icp) == 3 and len({e["agent"] for e in icp}) == 3 and len(seen_checks) == 3 and all("Objective: " in x and " Held: " in x for x in seen_checks)
       and r.get("runner_exit") == 0 and r.get("actions_upstream") == 0,
       f"11. on_complete: one stop per agent with its own text, the second complete ends it, no action step counted ({len(icp)} stops, rounds {r.get('rounds')}, actions {r.get('actions_upstream')})")
    links = [json.loads(x) for x in (rd / "links.jsonl").read_text().splitlines()] if (rd / "links.jsonl").exists() else []
    made = [x for x in links if x["event"] == "made"]
    dlv = [x for x in links if x["event"] == "delivered"]
    fwd = [s for s in SEEN if "[Forwarded from teammate A" in s["user"]]
    cs = [c for c in calls(r) if c["kind"] == "executor"]
    ok(len(made) >= 6 and len(dlv) >= 3 and all(x["from"] != x["to"] and x["tokens"] > 0 for x in made) and len(fwd) >= 3
       and all(c.get("extra_tokens", 0) > 0 for c in cs if c.get("extra_messages")),
       f"11. connect: {len(made)} links made, {len(dlv)} delivered, recorded with from/to/tokens; receivers saw them in their input; the call's input counts them")
    rows = [json.loads(x) for x in gzip.open(rd / "inputs.jsonl.gz", "rt")]
    with_note = [x for x in rows if any("TURN-NOTE" in str(m.get("content")) for m in x["messages"])]
    note_once = all(sum("TURN-NOTE" in str(m.get("content")) for m in x["messages"]) == 1 for x in with_note)
    ok(bool(with_note) and note_once and len(with_note) < len(rows),
       f"11. remind_turn: the text reached {len(with_note)} of {len(rows)} calls, once each (this call only)")
    tf = r["relay"].get("team_functions") or {}
    br = tf.get("branches") or {}
    ok(tf.get("fallbacks") == 0 and set(br) == {"on_complete", "connect", "remind_turn"} and all(br["remind_turn"].values()),
       f"11. the relay records the functions' calls and branches, no fallback ({tf.get('calls')}, fallbacks {tf.get('fallbacks')})")

    r = one(base, "e12", team=E12_BAD)
    tf = (r.get("relay") or {}).get("team_functions") or {}
    kinds = tf.get("fallback_kinds") or {}
    rd = RUN.RECORDS / r["batch"] / r["run"]
    links = [json.loads(x) for x in (rd / "links.jsonl").read_text().splitlines()] if (rd / "links.jsonl").exists() else []
    ok(r.get("runner_exit") == 0 and not links and not any(mark in s["last_tool"] for s in SEEN)
       and kinds.get("on_complete:type", 0) >= 3 and kinds.get("connect:recipient", 0) >= 1 and kinds.get("connect:not_verbatim", 0) >= 1
       and any(k.startswith("remind_turn:") for k in kinds),
       f"12. wrong values fall back to pi_0's and the run goes on: {kinds}")
    r = one(base, "e12", team={})
    tf = (r.get("relay") or {}).get("team_functions") or {}
    rd = RUN.RECORDS / r["batch"] / r["run"]
    ok(r.get("runner_exit") == 0 and not (rd / "links.jsonl").exists() and (r["relay"]["counts"].get("reminders") == 0)
       and r["relay"]["counts"].get("complete_intercepted") == 0 and r.get("rounds") == 7 and tf.get("branches") == {},
       f"12. pi_0's three functions: no link, no reminder, complete ends at once (rounds {r.get('rounds')})")


def main() -> int:
    if not POL.enforced():
        print("the sandbox is not enforced")
        return 2
    bad = LOCK.check()
    ok(not bad, "7. the runtime matches configs/agentworld_lock.json" + (f" ({bad[:2]})" if bad else ""))
    base = fake_service()

    r = one(base, "none")
    cs = [c for c in calls(r) if c["kind"] == "executor"]
    rd = RUN.RECORDS / r["batch"] / r["run"]
    chats = [json.loads(x) for x in (rd / "chats.jsonl").read_text().splitlines()] if (rd / "chats.jsonl").exists() else []
    ok(r.get("runner_exit") == 0 and r.get("rounds") == 7, f"1. none: the runner ended normally after 7 rounds (exit {r.get('runner_exit')}, rounds {r.get('rounds')})")
    ok(len(chats) == 3 and r.get("chat_actions") == 3, f"1. three chats went through the router ({len(chats)}) and are in the trajectory ({r.get('chat_actions')})")
    later = [s for s in SEEN if s["turn"] >= 2]
    ok(bool(later) and all(s["system"].count("from a teammate") >= 3 for s in later),
       "1. broadcast: from turn 2 on, every agent's system prompt shows all three messages")
    book = r["relay"]["cost_units"]
    ok(book == sum(c["units"] for c in calls(r) if c["kind"] in ("executor", "summary")) and book > 0,
       f"1. the cost book equals the sum of the call records ({book})")
    ok(all(c["server_in"] == 5000 for c in cs), "1. each call also carries the service's token counts")
    sealed = ROOT / "outputs" / "aw_sealed" / r["run"] / "checks.jsonl"
    rows = [json.loads(x) for x in sealed.read_text().splitlines()] if sealed.exists() else []
    msg = rows[0]["message"] if rows else None
    leaked = False
    if msg:
        for f in (ROOT / "outputs" / "aw_runs" / r["run"]).rglob("*"):
            if f.is_file() and msg in f.read_text(errors="replace"):
                leaked = True
    ok(len(rows) >= 1 and rows[0]["round"] == 6 and rows[0]["stop"] is False and msg and not leaked,
       f"1. early-stop check at round 6 answered 'go on'; its message is only in the sealed record (rows {len(rows)}, leaked {leaked})")
    ok(r.get("success") is False and r.get("psr") == 0.0, f"1. final scoring on the sealed side (success {r.get('success')}, psr {r.get('psr')})")

    r = one(base, "pi0_nocomm")
    offered = {t for s in SEEN for t in s["tools"]}
    rd = RUN.RECORDS / r["batch"] / r["run"]
    ok("chat" not in offered and "transfer_items" not in offered and not (rd / "chats.jsonl").exists() and r.get("runner_exit") == 0,
       f"2. pi0_nocomm: chat and transfer not offered, no chat at the router (offered {sorted(offered)})")

    # 8. pi0_verify
    import gzip
    import yaml
    from survival import aw_score as SCORE
    CHECK_MARK = "[COMPLETION CHECK]"
    ok(f'CHECK_MARK = "{CHECK_MARK}"' in (ROOT / "src/survival/aw_agentside/aw_agent.py").read_text(), "8. the marker matches the agent side")
    tdoc = yaml.safe_load(SCORE.task_files(TASK)[0].read_text())
    r = one(base, "pi0_verify")
    rd = RUN.RECORDS / r["batch"] / r["run"]
    ev = [json.loads(x) for x in (rd / "events.jsonl").read_text().splitlines()] if (rd / "events.jsonl").exists() else []
    icp = [e for e in ev if e["event"] == "complete_intercepted"]
    checks = [s["last_tool"] for s in SEEN if CHECK_MARK in s["last_tool"]]
    per_agent = {}
    for k in ("agent_1", "agent_2", "agent_3"):
        per_agent[tdoc[k]["username"]] = {i["item"] for i in tdoc[k]["inventory_items"]}
    own_ok = other_ok = True
    for e in icp:
        mine = per_agent[e["agent"]]
        others = set().union(*[v for n, v in per_agent.items() if n != e["agent"]]) - mine
        own_ok &= all(f"{i} x" in e["text"] for i in mine)
        other_ok &= not any(f"{i} x" in e["text"] for i in others)
    sealed = ROOT / "outputs" / "aw_sealed" / r["run"] / "checks.jsonl"
    smsg = [json.loads(x)["message"] for x in sealed.read_text().splitlines()] if sealed.exists() else []
    no_checker = all(m.split(":")[0] not in e["text"] for e in icp for m in smsg if m)
    ok(len(icp) == 3 and len({e["agent"] for e in icp}) == 3 and len(checks) == 3
       and all(tdoc["objectives"]["primary"] in e["text"] for e in icp),
       f"8. pi0_verify: 3 interceptions, one per agent, each with the objective text ({len(icp)} noted, {len(checks)} seen by the model)")
    ok(own_ok and other_ok and no_checker, f"8. the check text holds the agent's own items only and no checker wording (own {own_ok}, others absent {other_ok}, checker absent {no_checker})")
    # upstream counts neither sleep nor chat as an action step; the scripted agents only sleep, chat and complete, so
    # 0 means the intercepted complete was not counted either (counted, it would give 3)
    ok(r.get("runner_exit") == 0 and r.get("rounds") == 8 and r.get("actions_upstream") == 0,
       f"8. the second complete ends each agent; the check turn is not an action step (rounds {r.get('rounds')}, actions {r.get('actions_upstream')})")

    # 10. full inputs
    rows = []
    with gzip.open(rd / "inputs.jsonl.gz", "rt") as fh:
        rows = [json.loads(x) for x in fh]
    ex = [c for c in calls(r) if c["kind"] == "executor"]
    ok(len(rows) == len(ex) and all("Environment observation (radius 64)" in str(x["messages"][0]["content"]) for x in rows)
       and sum(1 for x in rows if "tools" in x) == 3,
       f"10. every call's full input saved ({len(rows)} rows for {len(ex)} calls; radius-64 observation in each; tools stored once per agent)")

    # 9. pi0_chatoff
    r = one(base, "pi0_chatoff")
    offered = {t for s in SEEN for t in s["tools"]}
    rd = RUN.RECORDS / r["batch"] / r["run"]
    ok("chat" not in offered and "transfer_items" in offered and not (rd / "chats.jsonl").exists()
       and all("=== NO CHAT ===" in s["user"] for s in SEEN) and all('"players": [' in s["system"] and '"name": "t09_' in s["system"] for s in SEEN[3:])
       and r.get("runner_exit") == 0,
       f"9. pi0_chatoff: chat not offered, transfer offered, no chat at the router, the prompt says so, players visible (offered {sorted(offered)})")

    e12_checks(base)

    LONG["on"] = True
    r = one(base, "pi0", window=12000)   # task 9: the first calls take 0.45-0.66 of this window; long replies fill it
    LONG["on"] = False
    cs = calls(r)
    summ = [c for c in cs if c["kind"] == "summary"]
    comp = sum(a["compactions"] for a in r["relay"]["agents"].values())
    ok(len(summ) >= 1 and comp >= 1 and any(s["notes"] >= 1 for s in SEEN) and r.get("runner_exit") == 0,
       f"3. pi0, small window: {comp} compactions, {len(summ)} summary calls booked, the summary note is in the context")

    r = one(base, "none", window=3000)
    ok(r["relay"]["counts"]["calls"] == 0 and r["relay"]["counts"]["over_window"] == 3 and r.get("runner_exit") == 0,
       f"4. a window smaller than the first call: no call, every agent stopped ({r['relay']['counts']})")

    r = one(base, "none", cost=0.01)
    ok(r["relay"]["counts"]["calls"] == 0 and r["relay"]["counts"]["skipped"] >= 3 and r.get("runner_exit") == 0 and (r.get("rounds") or 0) <= 2,
       f"5. a cost limit below one call: no call, turns skipped, the run ended ({r['relay']['counts']}, rounds {r.get('rounds')})")

    # 6. the runner's policy, tried directly
    work = ROOT / "outputs" / "aw_runs" / "pc-aw-probe"
    if work.exists():
        subprocess.run(["rm", "-rf", str(work)], check=True)
    (work / "w").mkdir(parents=True)
    (work / "p").mkdir()
    lsock = socket.socket()
    lsock.bind(("127.0.0.1", 0))
    lsock.listen(1)
    port = lsock.getsockname()[1]
    pol = RUN.runner_policy(work / "w", work / "p", 21999, port)
    pp = POL.write_policy(pol, work / "p" / "policy.json")
    env = POL.launcher_env(POL.private_env(work / "p", base={"PATH": "/usr/bin:/bin"}))
    POL.grant(work)
    probe = (
        "import socket, json\n"
        "out = {}\n"
        f"for k, p in (('split', '{ROOT}/sealed/agentworld_split/manifest.json'), ('clone', '{ROOT}/sealed/agentworld/repo/README.md')):\n"
        "    try:\n        open(p).read(1); out[k] = 'READ'\n    except Exception as e:\n        out[k] = type(e).__name__\n"
        f"for k, port in (('proxy', {POL.proxy_port()}), ('relay', {port})):\n"
        "    s = socket.socket()\n    s.settimeout(3)\n"
        "    try:\n        s.connect(('127.0.0.1', port)); out[k] = 'CONNECTED'\n    except Exception as e:\n        out[k] = type(e).__name__\n"
        "    s.close()\n"
        "print(json.dumps(out))\n")
    p = subprocess.run([*POL.launcher(pp), str(RUN.PY), "-c", probe], cwd=work / "w", env=env, capture_output=True, text=True, timeout=60)
    lsock.close()
    try:
        got = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        got = {"error": p.stderr[-300:]}
    ok(got.get("split") not in (None, "READ") and got.get("clone") not in (None, "READ") and got.get("proxy") != "CONNECTED"
       and got.get("relay") == "CONNECTED", f"6. the runner's sandbox: {got}")
    subprocess.run(["rm", "-rf", str(work)], check=True)

    print(json.dumps({"failed": FAILS}))
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
