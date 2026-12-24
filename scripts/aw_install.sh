#!/bin/bash
# AgentWorld runtime install, as done on 2026-12-24 (docs/AGENTWORLD.md §1). Run as root, OUTSIDE the sandbox
# (it fetches from the internet); it runs no AgentWorld code: Yarn's install scripts are disabled.
# Hosts it reaches: nodejs.org (Node 20 + SHASUMS256), registry.yarnpkg.com (npm packages), github.com
# (uWebSockets.js at a pinned commit), pypi.org / files.pythonhosted.org (three Python packages).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SRC=$ROOT/sealed/agentworld/repo            # the sealed clone (upstream 23a07d5)
RT=$ROOT/runtime/agentworld
V=v20.20.2
mkdir -p "$RT/dl" "$RT/app/packages"
cd "$RT/dl"
curl -sS -O "https://nodejs.org/dist/$V/node-$V-linux-x64.tar.xz"
curl -sS -O "https://nodejs.org/dist/$V/SHASUMS256.txt"
grep " node-$V-linux-x64.tar.xz$" SHASUMS256.txt | sha256sum -c -
tar -xJf "node-$V-linux-x64.tar.xz" -C "$RT" && mv "$RT/node-$V-linux-x64" "$RT/node" && chown -R root:root "$RT/node"
# only what the server needs: no tasks, no checkers, no runner
cp -a "$SRC/package.json" "$SRC/.yarnrc.yml" "$SRC/.yarn" "$SRC/tsconfig.json" "$SRC/.env.defaults" "$SRC/LICENSE" "$RT/app/"
for p in common server tools; do cp -a "$SRC/packages/$p" "$RT/app/packages/"; done
# protocol change 1: both listeners on 127.0.0.1 (see configs/agentworld.yaml)
python3 - "$RT/app/packages/server/src/network" <<'P'
import sys; from pathlib import Path
A = Path(sys.argv[1])
p = A / "api.ts"; t = p.read_text(); a = "app.use('/', router).listen(config.apiPort, () => {"; assert t.count(a) == 1
p.write_text(t.replace(a, "app.use('/', router).listen(config.apiPort, '127.0.0.1', () => {  // survival protocol change 1: loopback only"))
p = A / "sockets/uws.ts"; t = p.read_text(); a = ".listen(config.port, (socket: WS<ConnectionInfo>) => {"; assert t.count(a) == 1
p.write_text(t.replace(a, ".listen('127.0.0.1', config.port, (socket: WS<ConnectionInfo>) => {  // survival protocol change 1: loopback only"))
P
cd "$RT/app"
PATH=$RT/node/bin:$PATH YARN_ENABLE_TELEMETRY=0 YARN_ENABLE_SCRIPTS=false YARN_ENABLE_GLOBAL_CACHE=false HUSKY=0 \
  node .yarn/releases/yarn-4.0.0-rc.40.cjs workspaces focus @kaetram/server --production > "$RT/install.log" 2>&1
cd "$RT"
uv venv -q -p /usr/bin/python3 venv
VIRTUAL_ENV=$RT/venv uv pip install -q "requests>=2.31.0" "PyYAML>=6.0.0" "Jinja2>=3.1.0"
# protocol change 2: compile the server to one JavaScript file, confined (tsx needs a passwd entry the agent user lacks)
cd "$ROOT" && .venv/bin/python scripts/aw_build_server.py
