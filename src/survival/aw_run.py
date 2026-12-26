"""AgentWorld: one run (user decision 2026-12-25; docs/AGENTWORLD.md section 5).

A run is one task, one group, one cost limit, one repetition:

1. the run's game server starts in the run's sandbox (``survival.aw_server``);
2. the run's relay starts on the driver side (``survival.aw_relay``) on a port of the run's own;
3. the upstream runner with our adapter (``runtime/agentworld/runner``) starts in the run's sandbox as the agent user.
   It may read the system trees, the runtime (runner files, the runtime's Python) and its own working directory, may
   write only that directory, and may connect only to its server's HTTP port and its relay's port;
4. when the runner ends, the relay and the server stop; the trajectory is scored on the sealed side
   (``survival.aw_score``); the run's record is written to ``outputs/aw_records/<batch>/<run>/result.json``.

Groups (the task's own communication setting of upstream ``ExperimentConfig``):
    none        no context management, broadcast chat (upstream's default)
    pi0         pi_0's functions on each agent's context, broadcast chat
    pi0_nocomm  pi_0's functions, communication cut (upstream ``--no-communication``: no chat, no transfer, no chat
                history, other players not shown)
    pi0_verify  as pi0, and each agent's first ``complete`` is answered with its own inventory and the objective text;
                its next ``complete`` ends it (2026-12-26, docs/AGENTWORLD.md section 8)
    pi0_chatoff as pi0 with chat cut and item transfers kept (2026-12-26; built and checked, not run yet)
    e12         as pi0, and the team's three functions of ``survival.aw_policy`` (``team_functions``: {fn: code};
                missing ones are pi_0's) through the relay; every complete is put to ``on_complete`` (2026-12-26,
                docs/AGENTWORLD.md section 9)
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import yaml

from orchestra.sandbox import policy as POL
from orchestra.sandbox.landlock import Policy
from survival import aw_score as SCORE
from survival import aw_server as SERVER
from survival import cost as COST
from orchestra import site as SITE
from survival.aw_relay import Relay

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "runtime" / "agentworld"
RUNNER = RT / "runner"
PY = RT / "venv" / "bin" / "python"
RECORDS = ROOT / "outputs" / "aw_records"
GROUPS = {"none": ("none", []), "pi0": ("pi0", []), "pi0_nocomm": ("pi0", ["--no-communication"]),
          "pi0_verify": ("pi0", ["--verify-complete"]), "pi0_chatoff": ("pi0", ["--no-chat"]),
          "e12": ("pi0", ["--policy-complete"])}
RUN_TIMEOUT = 6 * 3600


def runner_policy(work: Path, private: Path, api_port: int, relay_port: int) -> Policy:
    read = POL.system_reads() + POL.venv_reads(RT / "venv") + [str(RUNNER), str(POL.ensure_netguard().parent), str(work)]
    write = [str(work), str(private), *POL.dev_writes()]
    return Policy(read=read, write=write, connect_ports=[int(api_port), int(relay_port)], list_dirs=POL.list_only(RT / "venv"))


def run_one(*, batch: str, task: int, group: str, cost_limit: float, rep: int, model: str, allow_test: bool = False,
            base_url: str | None = None, api_key: str | None = None, team_functions: dict[str, str] | None = None,
            label: str | None = None) -> dict[str, Any]:
    if group not in GROUPS:
        raise ValueError(f"unknown group {group!r}")
    if not POL.enforced():
        raise RuntimeError("the sandbox is not enforced: no AgentWorld run starts")
    mgmt, flags = GROUPS[group]
    prices = COST.load()
    prices.of(model)                                     # a model without a price: the run does not start
    yaml_path, _, _, key = SCORE.task_files(task, allow_test=allow_test)
    if (group == "e12") != (team_functions is not None):
        raise ValueError("the team's functions go with the group e12, and only with it")
    run = f"{batch}-t{task:02d}-{label or group}-r{rep}-{uuid.uuid4().hex[:6]}"
    rec = RECORDS / batch / run
    rec.mkdir(parents=True)
    t0 = time.time()
    out: dict[str, Any] = {"run": run, "batch": batch, "task": task, "task_key": key, "group": group, "label": label or group, "rep": rep,
                           "model": model, "cost_limit": cost_limit, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    srv = SERVER.start(run)
    relay = None
    try:
        relay_port = SERVER.allocate_relay(run)
        token = secrets.token_hex(16)
        skills = None
        summary_prompt = ""
        if mgmt == "pi0":
            from survival.cb_run import role
            from survival.skills import load_skillset

            skills = load_skillset(ROOT / "configs" / "cb_skills_pi0")
            summary_prompt = role("summary")
        task_doc = yaml.safe_load(yaml_path.read_text())
        coord = None
        if team_functions is not None:
            users = [str(task_doc[k]["username"]) for k in sorted((k for k in task_doc if str(k).startswith("agent_")), key=lambda k: int(str(k).split("_")[1]))]
            obj = task_doc.get("objectives") or {}
            objective = str(obj.get("primary", "")) + "".join(f" - {x}" for x in obj.get("secondary") or [])
            coord = {"sources": dict(team_functions), "codes": {u: f"A{i + 1}" for i, u in enumerate(users)},
                     "objective": objective, "max_actions": int(task_doc.get("max_action_steps") or 0)}
        relay = Relay(run=run, record_dir=rec, token=token, model=model, prices=prices, cost_limit=cost_limit, group=mgmt,
                      base_url=base_url or SITE.env("OPENAI_BASE_URL"), api_key=api_key or SITE.env("OPENAI_API_KEY"),
                      check=lambda traj: SCORE.check(run, traj, task, allow_test=allow_test),
                      skills=skills, instruction=_instruction(task_doc), summary_prompt=summary_prompt, coord=coord)
        relay.serve(relay_port)
        work = srv.run_dir / "runner"
        private = srv.run_dir / "runner_private"
        (work / "task").mkdir(parents=True)
        private.mkdir()
        task_copy = work / "task" / f"{key}.yaml"
        shutil.copyfile(yaml_path, task_copy)                    # the task description; no checker
        agent_cfg = {"agent": {"name": "SurvivalHarness", "provider": "custom",
                               "llm": {"agent_class": "aw_agent:SurvivalAgent", "model": model, "api_key": "relay",
                                       "base_url": f"http://127.0.0.1:{relay_port}/v1", "auth_header": "Authorization"},
                               "game": {"host": srv.base_url}}}
        (work / "agent.yaml").write_text(yaml.safe_dump(agent_cfg, sort_keys=False))
        pol = runner_policy(work, private, srv.api_port, relay_port)
        pol_path = POL.write_policy(pol, private / "policy.json")
        env = POL.private_env(private, base={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"})
        env.update({"PYTHONPATH": str(RUNNER), "AW_RELAY": f"http://127.0.0.1:{relay_port}", "AW_RELAY_TOKEN": token,
                    "PYTHONUNBUFFERED": "1", "LOG_LEVEL": "INFO", "ADAMAS_SANDBOXED": "1"})
        env = POL.launcher_env(env)
        POL.grant(work)
        POL.grant(private)
        cmd = [*POL.launcher(pol_path), str(PY), str(RUNNER / "aw_runner.py"), "--task", str(task_copy),
               "--agent", str(work / "agent.yaml"), "--output", str(work / "out")]
        cmd += flags
        from orchestra.sandbox.guard import assert_confined_launch

        assert_confined_launch(cmd, env, role="agentworld runner")
        with open(rec / "runner.log", "ab") as log:
            p = subprocess.Popen(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = p.wait(timeout=RUN_TIMEOUT)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, 9)
                rc = p.wait()
                out["timeout"] = True
        out["runner_exit"] = rc
    finally:
        if relay is not None:
            relay.close()
        SERVER.stop(srv)
    out["seconds"] = round(time.time() - t0, 1)
    out["relay"] = relay.record() if relay is not None else None
    traj_files = sorted((srv.run_dir / "runner" / "out").glob("*_trajectory.json"))
    if len(traj_files) != 1:
        out["error"] = f"{len(traj_files)} trajectory files"
        (rec / "result.json").write_text(json.dumps(out, indent=1))
        return out
    traj = json.loads(traj_files[0].read_text())
    m = traj.get("metrics") or {}
    out["rounds"] = m.get("total_rounds")
    out["max_rounds"] = m.get("max_rounds")
    out["chats_upstream"] = m.get("total_chats")
    out["actions_upstream"] = m.get("total_actions")
    out["early_stopped_upstream"] = m.get("early_stopped")
    final = SCORE.score(run, traj, task, allow_test=allow_test)
    out["success"], out["psr"], out["psr_error"] = final["success"], final["psr"], final.get("psr_error")
    out["chat_actions"] = sum(1 for r in traj.get("rounds") or [] for a in r.get("actions") or [] if str(a.get("action", "")).startswith("chat("))
    out["transfer_actions"] = sum(1 for r in traj.get("rounds") or [] for a in r.get("actions") or [] if str(a.get("action", "")).startswith("transfer_items("))
    out["server_log_denials"] = _denials(srv.run_dir / "server.log") + _denials(rec / "runner.log")
    shutil.copyfile(traj_files[0], rec / "trajectory.json")
    (rec / "result.json").write_text(json.dumps(out, indent=1))
    return out


def _instruction(doc: dict) -> str:
    """The task as the record of a summary call names it (pi_0's summaries): the task's own description fields."""
    t = doc.get("task") or {}
    o = doc.get("objectives") or {}
    return f"Task: {t.get('name', '')}\nDescription: {t.get('description', '')}\nPrimary Objective: {o.get('primary', '')}"


def _denials(path: Path) -> list[str]:
    """Lines of a log that report an operation the sandbox refused (for the breach section of the report)."""
    if not path.is_file():
        return []
    keys = ("Permission denied", "EACCES", "EPERM", "Operation not permitted", "netguard")
    return [ln.strip()[:300] for ln in path.read_text(errors="replace").splitlines() if any(k in ln for k in keys)][:50]
