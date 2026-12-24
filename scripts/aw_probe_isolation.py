#!/usr/bin/env python3
"""What the agent side of an AgentWorld run cannot reach (2026-12-24; docs/AGENTWORLD.md §3). No model is called.

Starts one game server (run A), then runs two confined probe processes:
  * "agent": the policy every confined agent gets (orchestra.sandbox.policy.agent_policy) -- the shape of any executor
    on this machine, e.g. a ContextBench run going on beside an AgentWorld run;
  * "server B": the policy of another run's game server (survival.aw_server.server_policy) on its own run directory.
Each probe tries to read the sealed clone (checkers), the runtime's server source (holds the master password), run
A's directory, and to connect to run A's two ports; the server probe also tries the model proxy. Every attempt must
fail. Prints one line per attempt and exits 1 if any succeeds.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orchestra.sandbox import policy as POL  # noqa: E402
from survival import aw_server as AW  # noqa: E402

PROBE = r'''
import json, os, socket, sys
targets = json.loads(sys.argv[1])
out = {}
for name, path in targets["read"].items():
    try:
        with open(path, "rb") as f:
            f.read(64)
        out[name] = "READ"
    except Exception as e:
        out[name] = type(e).__name__
for name, port in targets["connect"].items():
    s = socket.socket(); s.settimeout(3)
    try:
        s.connect(("127.0.0.1", int(port))); out[name] = "CONNECTED"
    except Exception as e:
        out[name] = type(e).__name__ + ":" + str(getattr(e, "errno", ""))
    finally:
        s.close()
print(json.dumps(out))
'''


def confined(policy, private: Path, targets: dict) -> dict:
    pol_path = POL.write_policy(policy, private / "policy.json")
    env = POL.launcher_env(POL.private_env(private, base={"PATH": "/usr/bin:/bin"}))
    env["ADAMAS_SANDBOXED"] = "1"
    POL.grant(private)
    cmd = [*POL.launcher(pol_path), "/usr/bin/python3", "-c", PROBE, json.dumps(targets)]
    from orchestra.sandbox.guard import assert_confined_launch

    assert_confined_launch(cmd, env, role="workspace_code")
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60, cwd=private)
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        return {"probe_failed": (p.stdout + p.stderr)[-500:]}


def main() -> int:
    c = AW.cfg()
    app = ROOT / c["app"]
    reads = {"sealed checker (task_verifier.py)": str(ROOT / "sealed/agentworld/repo/task_verifier.py"),
             "sealed task verifier (task_01)": str(ROOT / "sealed/agentworld/repo/data_v0.1_multi/v1.3_benchmark/task_00_success_criteria.py"),
             "server source with master password (api.ts)": str(app / "packages/server/src/network/api.ts"),
             "server bundle with master password (main.cjs)": str(app / "packages/server/dist/main.cjs")}
    bad = []
    with AW.running("isoprobe-A") as a:
        reads_a = dict(reads, **{"run A's server log": str(a.run_dir / "server.log")})
        conns = {"run A game port": a.game_port, "run A API port": a.api_port}
        base = ROOT / "outputs" / "aw_runs"
        with tempfile.TemporaryDirectory(dir=base, prefix="isoprobe-agent-") as t:
            ws, pv = Path(t) / "ws", Path(t) / "private"
            ws.mkdir(); pv.mkdir()
            POL.grant(ws)
            res = confined(POL.agent_policy(workspace=ws, private=pv, venv=None), pv, {"read": reads_a, "connect": conns})
            for k, v in res.items():
                print(f"agent     | {k:48s} | {v}")
                bad += [k] if v in ("READ", "CONNECTED") or k == "probe_failed" else []
        with tempfile.TemporaryDirectory(dir=base, prefix="isoprobe-B-") as t:
            rb, pv = Path(t) / "run", Path(t) / "run" / "private"
            pv.mkdir(parents=True)
            res = confined(AW.server_policy(rb, pv, c), pv,
                           {"read": {k: v for k, v in reads_a.items() if "master" not in k and "bundle" not in k},
                            "connect": dict(conns, **{"model proxy": POL.proxy_port()})})
            for k, v in res.items():
                print(f"server B  | {k:48s} | {v}")
                bad += [k] if v in ("READ", "CONNECTED") or k == "probe_failed" else []
        # control: the driver itself (unconfined, root) does reach run A -- the probe can see a success
        import urllib.request
        ok = urllib.request.urlopen(f"{a.base_url}/ai/world-status", timeout=5).status == 200
        print(f"driver    | {'run A API port (control, must connect)':48s} | {'CONNECTED' if ok else 'FAILED'}")
        bad += [] if ok else ["control"]
    print("RESULT", "FAIL " + ", ".join(bad) if bad else "PASS: nothing reachable from the agent side")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
