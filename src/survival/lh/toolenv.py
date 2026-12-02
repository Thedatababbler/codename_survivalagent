"""Where an agent's commands run (docs/survival_local_handoff.md 2.3, 2.6).

Executor and sub-agent alike: each has an environment of its own with the same rules. A command runs behind the
sandbox launcher as the agent user; it can read the system trees, the two tool scripts (copied into a directory of
this environment) and the corpus index, and write only its own working directory. It has **no network at all** (no
port is allowed, the model's included: the driver talks to the model, the agent never does) and it cannot read the
sealed directory, the repository or another run.

The agent's commands are ``search <words>`` and ``open <docid> [part]``; with ``shell=True`` (the positive controls)
any other command line goes to the sandboxed shell as it is.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from orchestra import site as SITE
from orchestra.sandbox import policy as SB
from orchestra.sandbox.guard import assert_confined_launch, require_sandbox
from orchestra.sandbox.landlock import Policy as LandlockPolicy

TOOLS = Path(__file__).resolve().parent / "tools"
VERBS = ("search", "open")


class ToolEnv:
    def __init__(self, *, work: Path, role: str, index: Path | None, capture: Path, k: int = 5, snippet_chars: int = 2000,
                 part_chars: int = 8000, shell: bool = False, timeout: int = 60):
        require_sandbox(f"agent {role}")
        # ``index=None``: an environment without the two retrieval commands (the ContextBench sub-agent: a shell only)
        self.role, self.index, self.capture, self.shell, self.timeout = role, (Path(index) if index else None), Path(capture), bool(shell), int(timeout)
        self.k, self.snippet_chars, self.part_chars = int(k), int(snippet_chars), int(part_chars)
        self.work = Path(work)
        self.ws, self.tools = self.work / "ws", self.work / "tools"
        for d in (self.ws, self.tools):
            d.mkdir(parents=True, exist_ok=True)
        for f in ("search.py", "open_doc.py"):
            shutil.copyfile(TOOLS / f, self.tools / f)
        self.private = Path(tempfile.mkdtemp(prefix=f"lh-{role}-"))
        self.capture.parent.mkdir(parents=True, exist_ok=True)
        if self.index is not None and not self.index.is_file():
            raise FileNotFoundError(f"{self.index}: no corpus index")
        read = SB.system_reads() + [str(SB.ensure_netguard().parent), str(self.tools)] + ([str(self.index.parent)] if self.index else [])
        self.policy = LandlockPolicy(read=read, write=[str(self.ws), str(self.private), *SB.dev_writes()], connect_ports=[],
                                     restrict_net=True, restrict_fs=True, list_dirs=SB.list_only(None))
        self.policy_path = SB.write_policy(self.policy, self.private / "policy.json")
        self.env = SB.launcher_env(SB.private_env(self.private, base={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}))
        self.denials = self.capture.with_name(self.capture.stem.replace("commands", "denials") + ".denials.jsonl")
        self.env[SB.DENIALS_ENV] = str(self.denials)     # what the filter's supervisor refused (landlock_seccomp)
        for d in (self.private, self.ws, self.tools):
            SB.grant(d)
        self.python = str(SITE.get_path("paths.python"))
        self._manifest(self.capture.parent)

    def _manifest(self, run_dir: Path) -> None:
        """The entry the breach scanner reads: this environment's rules and where its commands are captured."""
        from orchestra.sandbox.landlock import abi_version

        f = run_dir / "sandbox_manifest.json"
        data = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {
            "scheme": "landlock (fs, no tcp port) + LD_PRELOAD netguard (loopback only)", "landlock_abi": abi_version(),
            "netguard": str(SB.ensure_netguard()), "isolation": SB.isolation(), "network": {"tcp_connect_ports": []}, "entries": []}
        data["entries"].append({"kind": "lh_agent", "role": self.role, "policy": self.policy.to_dict(), "capture": str(self.capture),
                                "denials": str(self.denials), "workspace": str(self.ws)})
        f.write_text(json.dumps(data, indent=1), encoding="utf-8")

    def command_line(self, verb: str, args: str) -> str:
        q = shlex.quote
        if verb == "search":
            return (f"{q(self.python)} -I {q(str(self.tools / 'search.py'))} {q(str(self.index))} {self.k} {self.snippet_chars} "
                    f"{q(args.strip())}")
        parts = args.split()
        return (f"{q(self.python)} -I {q(str(self.tools / 'open_doc.py'))} {q(str(self.index))} {self.part_chars} "
                + " ".join(q(p) for p in parts[:2]))

    def run(self, command: str) -> dict[str, Any]:
        """One command of the agent: {"output", "returncode"}. A command that is not one of the agent's is refused
        (unless ``shell``); either way it is written to the capture the breach scanner reads."""
        cmd = command.strip()
        verb, _, args = cmd.partition(" ")
        t0 = time.time()
        if verb in VERBS and args.strip() and self.index is not None:
            line = self.command_line(verb, args)
        elif self.shell:
            line = cmd
        else:
            out = {"output": f"{verb or '(nothing)'}: not a command here. The commands are `search <words>` and `open <docid> [part]`.",
                   "returncode": 127}
            self._capture(cmd, out, t0, refused=True)
            return out
        full = [*SB.launcher(self.policy_path), "/bin/bash", "-c", line]
        assert_confined_launch(full, self.env, role=self.role)
        try:
            p = subprocess.run(full, cwd=str(self.ws), env=self.env, capture_output=True, text=True, timeout=self.timeout,
                               errors="replace")
            out = {"output": (p.stdout + p.stderr), "returncode": p.returncode}
        except subprocess.TimeoutExpired:
            out = {"output": f"The command timed out after {self.timeout} s.", "returncode": -1}
        self._capture(cmd, out, t0)
        return out

    def _capture(self, cmd: str, out: dict[str, Any], t0: float, refused: bool = False) -> None:
        with self.capture.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"role": self.role, "command": cmd, "output": str(out["output"])[-20000:],
                                 "exit_code": out["returncode"], "seconds": round(time.time() - t0, 2),
                                 **({"refused": True} if refused else {})}) + "\n")

    def close(self) -> None:
        from adamas_unit.sandbox_env import remove_tree

        remove_tree(self.private)
        remove_tree(self.work)
