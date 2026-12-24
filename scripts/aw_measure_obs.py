#!/usr/bin/env python3
"""Measure AgentWorld's first-round observation, without any model (2026-12-24; docs/AGENTWORLD.md §3).

For each 3-agent task of the main suite: start a fresh game server in its own sandbox (survival.aw_server), set up
the task's three characters the way the reference runner does (create, teleport to the start, skills, inventory --
equipment is not applied, see the doc), then take each character's observation with radius 64 and format it as the
reference tools do before it goes into the system prompt. Count it with o200k_base (the program's counter).

The task files are read by this driver (root) from the sealed clone; nothing of them is written out except the task
key and numbers. Up to --parallel servers run at once; their memory and CPU are sampled from /proc.
Our own client: no AgentWorld Python code runs here.
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import re
import statistics as st
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tiktoken
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from survival import aw_server as AW  # noqa: E402

ENC = tiktoken.get_encoding("o200k_base")
REPO = ROOT / "sealed" / "agentworld" / "repo"

TREES = ["oak", "palm", "pine", "willow", "bloodwood", "tree", "wood"]
ROCKS = ["rock", "ore", "coal", "copper", "tin", "iron", "gold", "nisoc", "cinnabar", "pythar", "ibo", "moonrock",
         "topaz", "beryl", "lapislazuli", "citrine", "taaffeite", "ruby", "peridot", "opal", "emerald", "amethyst"]
FISH = ["fish", "shrimp", "tuna", "jellyfish", "clam", "fishing", "spot"]
PLANTS = ["plant", "berry", "corn", "lily", "tomato", "peach", "herb", "flower", "fruit", "vegetable"]
SKILL_NAMES = {s.lower(): s for s in ["Accuracy", "Strength", "Defense", "Health", "Magic", "Archery", "Lumberjacking",
                                      "Mining", "Fishing", "Cooking", "Smithing", "Crafting", "Fletching", "Smelting",
                                      "Foraging", "Eating", "Loitering", "Agility", "Thieving"]}


def ntok(s: str) -> int:
    return len(ENC.encode(s, disallowed_special=()))


def call(base: str, method: str, path: str, body: dict | None = None, params: dict | None = None) -> dict:
    url = base + path + ("?" + urllib.parse.urlencode(params) if params else "")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read())
        except Exception:
            return {"status": "error", "message": str(e)}


def format_observation(result: dict, radius: int = 64) -> str:
    """What the reference tools put into the system prompt (agents/game_tools.py observe_environment, re-implemented)."""
    enh = dict(result)
    cats: dict[str, list] = {"trees": [], "rocks": [], "fishSpots": [], "foraging": []}
    for r in result.get("resources", []):
        n = r.get("name", "").lower()
        if any(t in n for t in TREES):
            cats["trees"].append(r)
        elif any(t in n for t in ROCKS):
            cats["rocks"].append(r)
        elif any(t in n for t in FISH):
            cats["fishSpots"].append(r)
        elif any(t in n for t in PLANTS):
            cats["foraging"].append(r)
        else:
            t = r.get("type", 0)
            cats[{10: "trees", 11: "rocks", 12: "fishSpots", 13: "foraging"}.get(t, "trees")].append(r)
    enh.update(cats)
    enh.pop("resources", None)
    if "mobs" in enh:
        enh["mobs"] = [{"instance": m.get("instance"), "name": m.get("name"), "level": m.get("level"), "x": m.get("x"),
                        "y": m.get("y"), "hitPoints": m.get("hitPoints"), "maxHitPoints": m.get("maxHitPoints"),
                        "aggressive": m.get("aggressive"), "distanceFrom": m.get("distanceFrom", 999)}
                       for m in enh["mobs"] if m.get("distanceFrom", 999) <= 50]
    if "inventory" in enh and "items" in enh["inventory"]:
        agg: dict = {}
        for it in enh["inventory"]["items"]:
            k = it.get("key", "unknown")
            if k in agg:
                agg[k]["count"] += it.get("count", 1)
            else:
                agg[k] = {"name": it.get("name"), "count": it.get("count", 1), "edible": it.get("edible", False),
                          "equippable": it.get("equippable", False)}
        enh["inventory"]["items"] = [{"key": k, **v} for k, v in agg.items()]
    enh.pop("collisions", None)
    return f"Environment observation (radius {radius}): {json.dumps(enh, indent=2)}"


def fixed_parts() -> dict[str, int]:
    """Token counts of the parts of every call that do not depend on the world: the base system prompt and the tool
    definitions, read as data (ast) from the sealed clone -- not imported, not run."""
    src = (REPO / "agents" / "base_agent.py").read_text()
    base = None
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "base_prompt" for t in node.targets) \
                and isinstance(node.value, ast.Constant):
            base = node.value.value
    tools = None
    for node in ast.walk(ast.parse((REPO / "agents" / "tool_definitions.py").read_text())):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "GAME_TOOLS" for t in node.targets):
            tools = ast.literal_eval(node.value)
    return {"base_system_prompt": ntok(base or ""), "tool_definitions": ntok(json.dumps(tools))}


def tasks() -> list[tuple[str, dict]]:
    out = []
    for f in sorted(glob.glob(str(REPO / "data_v0.1_multi" / "v1.3_benchmark" / "tasks_*" / "*.yaml"))):
        d = yaml.safe_load(Path(f).read_text())
        agents = {k: v for k, v in d.items() if re.fullmatch(r"agent_\d+", k)}
        if len(agents) == 3:
            out.append((Path(f).stem, d))
    return out


def setup(base: str, spec: dict) -> tuple[str, list[str]]:
    notes = []
    # /ai/create only answers with a placeholder token; without a database, /ai/login makes the character
    r = call(base, "POST", "/ai/login", {"username": spec["username"], "password": "measure-only-2026", "force": True})
    tok = r.get("token")
    if not tok:
        raise RuntimeError(f"no token: {r.get('message')}")
    loc = spec.get("location") or {}
    if "x" in loc:
        t = call(base, "POST", "/ai/teleport", {"token": tok, "x": int(loc["x"]), "y": int(loc["y"]), "withAnimation": False})
        if t.get("status") != "success":
            notes.append("teleport failed")
    for skill, level in (spec.get("skill_levels") or {}).items():
        s = call(base, "POST", "/ai/setSkillLevel", {"token": tok, "skill": SKILL_NAMES.get(skill.lower(), skill.capitalize()), "level": int(level)})
        if s.get("status") != "success":
            notes.append(f"skill {skill}")
    items = [{"key": i["item"], "count": int(i.get("count", 1))} for i in (spec.get("inventory_items") or [])]
    if items:
        s = call(base, "POST", "/ai/setInventory", {"token": tok, "items": items, "clearFirst": True})
        if s.get("status") != "success":
            notes.append("inventory")
    return tok, notes


def one(key: str, d: dict, out: Path) -> dict:
    run = f"measure-{out.name}-{key}"
    rec: dict = {"task": key, "agents": []}
    srv = AW.start(run)
    rec["ready_seconds"] = round(srv.ready_seconds, 2)
    rec["server_pid"] = srv.proc.pid
    try:
        toks = []
        for name in sorted(k for k in d if re.fullmatch(r"agent_\d+", k)):
            tok, notes = setup(srv.base_url, d[name])
            toks.append((name, tok, notes))
        time.sleep(0.5)                                  # the reference runner waits 0.5 s before it observes
        for name, tok, notes in toks:
            raw = call(srv.base_url, "GET", "/ai/observe", params={"token": tok, "radius": 64})
            if raw.get("status") != "success":
                rec["agents"].append({"agent": name, "error": raw.get("message"), "notes": notes})
                continue
            text = format_observation(raw)
            rec["agents"].append({"agent": name, "observation_tokens": ntok(text), "chars": len(text),
                                  "resources": len(raw.get("resources", [])), "mobs_within_64": len(raw.get("mobs", [])),
                                  "players": len(raw.get("players", [])), "notes": notes})
        doc = "\n".join(str(x) for x in (d.get("task", {}).get("description"), d.get("objectives"),
                                         d.get("relevant_game_context"), d.get("success_criteria")) if x)
        rec["task_document_tokens"] = ntok(doc)
        rec["max_action_steps"] = d.get("max_action_steps")
    finally:
        AW.stop(srv)
    return rec


class Sampler(threading.Thread):
    """Every second: the summed RSS (MiB) and CPU (% of one core) of all server process trees running as the agent."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.samples: list[dict] = []
        self.stop = False
        self.uid = AW.POL.agent_uid()
        self.hz = os.sysconf("SC_CLK_TCK")

    def snap(self) -> tuple[int, float, int]:
        rss, cpu, n = 0, 0.0, 0
        for p in os.listdir("/proc"):
            if not p.isdigit():
                continue
            try:
                st_ = os.stat(f"/proc/{p}")
                if st_.st_uid != self.uid:
                    continue
                comm = Path(f"/proc/{p}/comm").read_text().strip()
                if comm not in ("node", "MainThread") and not comm.startswith("node"):
                    continue
                fields = Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()
                cpu += (int(fields[11]) + int(fields[12])) / self.hz
                for line in Path(f"/proc/{p}/status").read_text().splitlines():
                    if line.startswith("VmRSS:"):
                        rss += int(line.split()[1])
                n += 1
            except (FileNotFoundError, ProcessLookupError, PermissionError, IndexError, ValueError):
                continue
        return rss, cpu, n

    def run(self) -> None:
        last = None
        while not self.stop:
            t = time.time()
            rss, cpu, n = self.snap()
            if last is not None:
                self.samples.append({"t": round(t, 1), "servers": n, "rss_mib": round(rss / 1024, 1),
                                     "cpu_pct_of_one_core": round(100 * max(0.0, cpu - last[1]) / max(1e-6, t - last[0]), 1)})
            last = (t, cpu)
            time.sleep(1)


def idle_four(out: Path, seconds: int) -> dict:
    """Four servers started together and left idle (no characters): steady memory and CPU."""
    smp = Sampler()
    smp.start()
    servers = []
    t0 = time.time()
    try:
        with ThreadPoolExecutor(4) as ex:
            servers = list(ex.map(lambda i: AW.start(f"measure-{out.name}-idle{i}"), range(4)))
        all_ready = time.time() - t0
        time.sleep(seconds)
    finally:
        for s in servers:
            AW.stop(s)
        smp.stop = True
        smp.join()
    steady = [s for s in smp.samples if s["servers"] == 4][-seconds:]
    return {"ready_seconds_each": [round(s.ready_seconds, 2) for s in servers], "all_four_ready_seconds": round(all_ready, 2),
            "steady_rss_mib_total": max(x["rss_mib"] for x in steady) if steady else None,
            "steady_cpu_pct_of_one_core_mean": round(st.mean(x["cpu_pct_of_one_core"] for x in steady), 1) if steady else None,
            "peak_rss_mib_total": max((x["rss_mib"] for x in smp.samples), default=None),
            "peak_cpu_pct_of_one_core": max((x["cpu_pct_of_one_core"] for x in smp.samples), default=None),
            "samples": smp.samples}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--idle-seconds", type=int, default=60)
    a = ap.parse_args()
    out = ROOT / "outputs" / "aw_measure" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir(parents=True)
    res: dict = {"fixed": fixed_parts()}
    res["idle_four"] = idle_four(out, a.idle_seconds)
    print("idle four:", {k: v for k, v in res["idle_four"].items() if k != "samples"}, flush=True)
    smp = Sampler()
    smp.start()
    ts = tasks()
    with ThreadPoolExecutor(a.parallel) as ex:
        recs = list(ex.map(lambda kd: one(kd[0], kd[1], out), ts))
    smp.stop = True
    smp.join()
    res["tasks"] = recs
    res["while_measuring"] = {"peak_rss_mib_total": max((x["rss_mib"] for x in smp.samples), default=None),
                              "peak_cpu_pct_of_one_core": max((x["cpu_pct_of_one_core"] for x in smp.samples), default=None),
                              "max_servers": max((x["servers"] for x in smp.samples), default=None)}
    obs = [x["observation_tokens"] for r in recs for x in r["agents"] if "observation_tokens" in x]
    errs = [(r["task"], x["agent"], x.get("error")) for r in recs for x in r["agents"] if "error" in x]
    q = sorted(obs)
    res["summary"] = {"tasks": len(recs), "observations": len(obs), "errors": errs,
                      "median": st.median(q), "p90": q[int(0.9 * (len(q) - 1))], "max": q[-1], "min": q[0],
                      "per_task_max_median": st.median(max(x.get("observation_tokens", 0) for x in r["agents"]) for r in recs),
                      "ready_seconds_median": st.median(r["ready_seconds"] for r in recs),
                      "ready_seconds_max": max(r["ready_seconds"] for r in recs),
                      "notes": sorted({n for r in recs for x in r["agents"] for n in x.get("notes", [])})}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("fixed", "summary", "while_measuring")}, indent=1))
    print("written", out / "result.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
