"""One AgentWorld game server per run, inside that run's sandbox (user decision 2026-12-24; docs/AGENTWORLD.md).

The server is third-party code, so it runs confined like any workspace code: Landlock file rules, the network guard,
and the ordinary agent user. It reads only the system trees and the stripped runtime (``runtime/agentworld``: Node,
the server/common/tools packages, node_modules -- no tasks, no checkers); it writes only its own run directory.
It may connect to no TCP port at all. Its two ports come from a range that no other confined process may connect
to, so runs running side by side cannot see each other's server.

Each run gets its own tree ``outputs/aw_runs/<run>/app`` that mirrors the runtime with symlinks, so the server's
relative paths (``../../.env``, ``./cache``, ``../logs``) land in the run's own directory.
"""

from __future__ import annotations

import fcntl
import json
import os
import signal
import socket
import subprocess
import threading
import time
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import yaml

from orchestra.sandbox import policy as POL
from orchestra.sandbox.landlock import Policy

ROOT = Path(__file__).resolve().parents[2]
CFG_PATH = ROOT / "configs" / "agentworld.yaml"


def cfg() -> dict[str, Any]:
    return yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))


class ServerError(RuntimeError):
    pass


@dataclass
class Server:
    run: str
    run_dir: Path
    game_port: int
    api_port: int
    proc: subprocess.Popen
    started: float
    ready_seconds: float = 0.0
    timings: dict | None = None      # seconds from start() entry to each step (finding the parallel start delay)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.api_port}"


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def check_port_range(c: dict[str, Any]) -> None:
    """The range must stay outside every port a confined process may connect to."""
    first, last = int(c["ports"]["first"]), int(c["ports"]["last"])
    reach = set(POL.net_ports())
    bad = [p for p in range(first, last + 1) if p in reach]
    if bad or first < 1024 or last > 65535 or first > last:
        raise ServerError(f"port range {first}-{last} overlaps what confined processes may reach ({bad[:3]}) or is invalid")


@contextmanager
def _ports_lock(runs: Path) -> Iterator[Path]:
    runs.mkdir(parents=True, exist_ok=True)
    with open(runs / "ports.lock", "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield runs / "ports.json"
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def allocate(run: str, c: dict[str, Any]) -> tuple[int, int]:
    """A (game, api) pair no other live run holds and nothing listens on."""
    check_port_range(c)
    first, last = int(c["ports"]["first"]), int(c["ports"]["last"])
    with _ports_lock(ROOT / c["runs_dir"]) as book_path:
        book = json.loads(book_path.read_text()) if book_path.exists() else {}
        # keep a pair while its server lives, or while it is still starting (no pid yet, within the start timeout)
        fresh = float(c["start_timeout_seconds"]) + 30
        book = {k: v for k, v in book.items()
                if (v.get("pid") and _alive(v["pid"])) or (v.get("pid") is None and time.time() - v.get("since", 0) < fresh)}
        held = {p for v in book.values() for p in (v["game"], v["api"], v.get("relay")) if p}
        for g in range(first - first % 2, last, 2):
            if g < first or g + 1 > last or g in held or g + 1 in held:
                continue
            if _port_free(g) and _port_free(g + 1):
                book[run] = {"game": g, "api": g + 1, "pid": None, "since": time.time()}
                book_path.write_text(json.dumps(book, indent=1))
                return g, g + 1
    raise ServerError("no free port pair in the AgentWorld range")


def allocate_relay(run: str) -> int:
    """One more port of the range for the run's relay (survival.aw_relay), held under the run's entry of the book; the
    run's server must have been started (its pair is in the book)."""
    c = cfg()
    first, last = int(c["ports"]["first"]), int(c["ports"]["last"])
    with _ports_lock(ROOT / c["runs_dir"]) as book_path:
        book = json.loads(book_path.read_text()) if book_path.exists() else {}
        if run not in book:
            raise ServerError(f"{run}: no port pair in the book (start the server first)")
        held = {p for v in book.values() for p in (v["game"], v["api"], v.get("relay")) if p}
        for p in range(last, first - 1, -1):           # from the top: the pairs are taken from the bottom
            if p not in held and _port_free(p):
                book[run]["relay"] = p
                book_path.write_text(json.dumps(book, indent=1))
                return p
    raise ServerError("no free port for the relay in the AgentWorld range")


def _record_pid(run: str, pid: int, c: dict[str, Any]) -> None:
    with _ports_lock(ROOT / c["runs_dir"]) as book_path:
        book = json.loads(book_path.read_text()) if book_path.exists() else {}
        if run in book:
            book[run]["pid"] = pid
            book_path.write_text(json.dumps(book, indent=1))


def _release(run: str, c: dict[str, Any]) -> None:
    with _ports_lock(ROOT / c["runs_dir"]) as book_path:
        book = json.loads(book_path.read_text()) if book_path.exists() else {}
        book.pop(run, None)
        book_path.write_text(json.dumps(book, indent=1))


def _mirror(app: Path, dest: Path) -> Path:
    """dest/{.env.defaults, node_modules@, packages/{common@,tools@,server/{src@,data@,package.json@,tsconfig.json@,
    node_modules@}}}; returns the server's working directory."""
    dest.mkdir(parents=True)
    (dest / ".env.defaults").write_bytes((app / ".env.defaults").read_bytes())
    (dest / "node_modules").symlink_to(app / "node_modules")
    (dest / "packages").mkdir()
    for p in ("common", "tools"):
        (dest / "packages" / p).symlink_to(app / "packages" / p)
    srv = dest / "packages" / "server"
    srv.mkdir()
    for n in os.listdir(app / "packages" / "server"):
        (srv / n).symlink_to(app / "packages" / "server" / n)
    return srv


# The system read list is computed once per process and then cached (orchestra.sandbox.policy), but the computation
# itself is not locked: servers started from several threads at once each computed it, contending for the
# interpreter (2026-12-25: four at once took 31 s each instead of 2.8 s once). Built under this lock, the first
# start computes it and the others find it in the cache. The sandbox code itself is unchanged.
_POLICY_LOCK = threading.Lock()


def server_policy(run_dir: Path, private: Path, c: dict[str, Any]) -> Policy:
    rt = ROOT / c["runtime_dir"]
    read = POL.system_reads() + [str(rt), str(POL.ensure_netguard().parent), str(run_dir)]
    write = [str(run_dir), str(private), *POL.dev_writes()]
    # no TCP connect at all: the server needs none (no hub, no database, no telemetry)
    return Policy(read=read, write=write, connect_ports=[], list_dirs=POL.list_only(None))


def start(run: str, *, env_extra: dict[str, str] | None = None, log_to: Path | None = None) -> Server:
    """Start the run's server and wait until its HTTP API answers. The caller must call stop()."""
    if not POL.enforced():
        raise ServerError("the sandbox is not enforced: the game server (third-party code) may not start")
    T0 = time.time()
    marks: dict[str, float] = {}
    c = cfg()
    game, api = allocate(run, c)
    marks["allocated"] = time.time() - T0
    run_dir = ROOT / c["runs_dir"] / run
    if run_dir.exists():
        _release(run, c)
        raise ServerError(f"{run_dir} exists: one directory per run")
    try:
        cwd = _mirror(ROOT / c["app"], run_dir / "app")
        settings = {"PORT": game, "API_PORT": api, "HOST": "127.0.0.1", "SKIP_DATABASE": "true", "HUB_ENABLED": "false",
                    "REGION_CACHE": "false", "SENTRY_DSN": "", "DISCORD_ENABLED": "false", "TUTORIAL_ENABLED": "false",
                    "MAX_PLAYERS": 64}
        (run_dir / "app" / ".env").write_text("".join(f"{k}={v}\n" for k, v in settings.items()))
        private = run_dir / "private"
        private.mkdir()
        marks["mirrored"] = time.time() - T0
        with _POLICY_LOCK:
            pol = server_policy(run_dir, private, c)
        marks["policy_built"] = time.time() - T0
        pol_path = POL.write_policy(pol, private / "policy.json")
        marks["policy_written"] = time.time() - T0
        node = ROOT / c["node"]
        bundle = ROOT / c["app"] / "packages" / "server" / "dist" / "main.cjs"   # scripts/aw_build_server.py (change 2)
        if not bundle.is_file():
            raise ServerError(f"{bundle} missing: run scripts/aw_build_server.py")
        env = POL.private_env(private, base={"PATH": f"{node.parent}:/usr/bin:/bin", "NODE_ENV": "", **(env_extra or {})})
        env.pop("NODE_ENV")
        env = POL.launcher_env(env)
        env["ADAMAS_SANDBOXED"] = "1"
        POL.grant(run_dir)
        marks["granted"] = time.time() - T0
        full = [*POL.launcher(pol_path), str(node), "./dist/main.cjs"]
        from orchestra.sandbox.guard import assert_confined_launch

        assert_confined_launch(full, env, role="workspace_code")
        marks["checked"] = time.time() - T0
        out = open(log_to or run_dir / "server.log", "ab")
        t0 = time.time()
        proc = subprocess.Popen(full, cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        marks["spawned"] = time.time() - T0
        _record_pid(run, proc.pid, c)
        srv = Server(run, run_dir, game, api, proc, t0, timings=marks)
        deadline = t0 + float(c["start_timeout_seconds"])
        while time.time() < deadline:
            if proc.poll() is not None:
                raise ServerError(f"server exited with {proc.returncode} before it answered; see {run_dir / 'server.log'}")
            try:
                with urllib.request.urlopen(f"{srv.base_url}/ai/world-status", timeout=2) as r:
                    if r.status == 200:
                        srv.ready_seconds = time.time() - t0
                        marks["ready"] = time.time() - T0
                        return srv
            except Exception:
                pass
            time.sleep(0.25)
        stop(srv)
        raise ServerError(f"server did not answer within {c['start_timeout_seconds']} s")
    except BaseException:
        _release(run, c)
        raise


def stop(srv: Server) -> None:
    """Stop the run's server: its whole process group, by the group of the process this module started."""
    if srv.proc.poll() is None:
        try:
            os.killpg(srv.proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            srv.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(srv.proc.pid, signal.SIGKILL)
            srv.proc.wait(timeout=15)
    _release(srv.run, cfg())


@contextmanager
def running(run: str, **kw: Any) -> Iterator[Server]:
    srv = start(run, **kw)
    try:
        yield srv
    finally:
        stop(srv)
