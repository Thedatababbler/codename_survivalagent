#!/usr/bin/env python3
"""Compile the AgentWorld game server to one JavaScript file, confined (2026-12-24; docs/AGENTWORLD.md §2).

Why: the upstream start command runs the TypeScript through tsx, which asks the OS for the current user's name; the
agent user has no passwd entry, so it dies. We do not touch /etc. Instead esbuild (from the runtime's node_modules)
bundles packages/server/src/main.ts with the workspace packages into dist/main.cjs; every npm package stays external
and is loaded from node_modules at run time. The build runs in the sandbox as the agent user, reading only the
runtime and writing only its own output directory; the driver then copies the file into the runtime (root-owned).
Same source, same game: this is a change of how it is started, not of what it does (recorded as protocol change 2).
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orchestra.sandbox import policy as POL  # noqa: E402
from orchestra.sandbox.landlock import Policy  # noqa: E402
from survival import aw_server as AW  # noqa: E402


def main() -> int:
    c = AW.cfg()
    rt, app = ROOT / c["runtime_dir"], ROOT / c["app"]
    out = ROOT / "outputs" / "aw_build" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    private = out / "private"
    private.mkdir(parents=True)
    pol = Policy(read=POL.system_reads() + [str(rt), str(POL.ensure_netguard().parent)],
                 write=[str(out), *POL.dev_writes()], connect_ports=[], list_dirs=POL.list_only(None))
    pol_path = POL.write_policy(pol, private / "policy.json")
    env = POL.launcher_env(POL.private_env(private, base={"PATH": "/usr/bin:/bin"}))
    env["ADAMAS_SANDBOXED"] = "1"
    POL.grant(out)
    esbuild = app / "node_modules" / "@esbuild" / "linux-x64" / "bin" / "esbuild"
    # every npm package stays external; the workspace packages (@kaetram/*) are bundled from source
    import json
    names: set[str] = set()
    for pkg in ("server", "common", "tools"):
        meta = json.loads((app / "packages" / pkg / "package.json").read_text())
        for k in ("dependencies", "devDependencies", "optionalDependencies"):
            names |= {n for n in (meta.get(k) or {}) if not n.startswith("@kaetram/")}
    externals = [f"--external:{n}" for n in sorted(names)]
    cmd = [*POL.launcher(pol_path), str(esbuild), "packages/server/src/main.ts", "--bundle", "--platform=node",
           "--format=cjs", "--target=node20", *externals, f"--tsconfig={app / 'tsconfig.json'}",
           "--preserve-symlinks", f"--outfile={out / 'main.cjs'}", "--log-level=warning"]
    from orchestra.sandbox.guard import assert_confined_launch

    assert_confined_launch(cmd, env, role="workspace_code")
    p = subprocess.run(cmd, cwd=app, env=env, capture_output=True, text=True)
    print(p.stdout[-3000:], p.stderr[-3000:])
    if p.returncode != 0 or not (out / "main.cjs").is_file():
        print("build failed", p.returncode)
        return 1
    dist = app / "packages" / "server" / "dist"
    dist.mkdir(exist_ok=True)
    shutil.copyfile(out / "main.cjs", dist / "main.cjs")
    digest = hashlib.sha256((dist / "main.cjs").read_bytes()).hexdigest()
    (rt / "server_build.txt").write_text(f"{out.name} sha256={digest}\n")
    print("built", dist / "main.cjs", digest, (dist / "main.cjs").stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
