#!/usr/bin/env python
"""The probe of an interleaved task (user decision 2026-12-13, second; docs/CONTEXTBENCH.md section 37).

One level, a few seeds. First pi_0 with no cost limit on every seed: its cost is that instance's C. Then every group
(pi_0, no management, g05, g08) under a cost limit of each share of C, one run per cell. The cost is the only hard
limit: the pool of compactions, and a number of handoffs that is never reached. It only starts ``scripts/cb_run.py``
of the run directory (which must be clean, at one commit). Costs quota: say the expected use first.

    python scripts/cb_probe_interleaved.py --root /root/projects/survival-test --family log_interleaved --level LI2400 \
        --tag li1 --seeds 6001 6002 --cap 28000000

The cap is checked before every start, the second try of a lost run included (li1 went over its cap by 218,827 when a
second try started unchecked, 2026-12-14): what has been used, plus the expected use of every run in flight and of the
next, must fit. ``--expect-share 0.5=1500000`` sets the expected use of the runs at one share; ``--order seed`` runs
every share of the first seed before the next seed (default ``share``: every seed at the first share first).
"""
from __future__ import annotations
import argparse, json, subprocess, sys, threading, time
from pathlib import Path

GROUPS = {"pi0": "configs/cb_skills_pi0", "none": "", "g05": "configs/cb_skills_e9_g05", "g08": "configs/cb_skills_e9_g08"}
SHARES = (0.5, 0.8)
NO_LIMIT_HANDOFFS = 1000
WIDTH = 6


def rows(d: Path) -> list[dict]:
    f = d / "runs.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.is_file() else []


def used(root: Path, tag: str) -> int:
    n = 0
    for d in (root / "outputs" / "cb").glob(f"{tag}-*"):
        got = set()
        for r in rows(d):
            got.add(r["run"]); n += int(r.get("prompt_tokens") or 0)
        for led in d.glob("*/ledger.json"):
            if led.parent.name not in got:
                try:
                    n += sum(int(e.get("prompt_tokens") or 0) for e in json.loads(led.read_text()).get("events", []) if e.get("event") == "charge")
                except Exception:
                    pass
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--family", required=True); ap.add_argument("--level", required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--cap", type=int, required=True); ap.add_argument("--free-tokens", type=int, default=4_500_000)
    ap.add_argument("--run-tokens", type=int, default=3_500_000); ap.add_argument("--expect", type=int, default=1_600_000)
    ap.add_argument("--free-expect", type=int, default=0); ap.add_argument("--expect-share", nargs="*", default=[])
    ap.add_argument("--order", choices=("share", "seed"), default="share")
    a = ap.parse_args()
    by_share = {float(k): int(v) for k, v in (x.split("=") for x in a.expect_share)}

    def expected(share: float | None) -> int:
        return (a.free_expect or a.expect) if share is None else by_share.get(share, a.expect)
    root = Path(a.root)
    log = root / "outputs" / "cb_probe" / a.tag; log.mkdir(parents=True, exist_ok=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(root), text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=str(root), text=True).strip():
        print("the run directory has changes; not started"); return 1
    print(f"COMMIT {head}", flush=True)
    lock, flying, flying_t, stop = threading.Lock(), [0], [0], [""]

    def one(rid: str, group: str, seed: int, limit: int, cap: int, share: float | None) -> dict | None:
        """One run (made again once when it ends without a result); None when it has no result or the batch stopped."""
        d = root / "outputs" / "cb" / rid
        for attempt in (1, 2):
            have = [r for r in rows(d) if r["seed"] == seed]
            if have:
                return have[-1]
            if attempt == 2:
                with lock:
                    room = a.cap - used(root, a.tag) - flying_t[0]      # flying_t includes this run's own expectation
                    if room < 0:
                        stop[0] = stop[0] or f"token cap: {rid} seed {seed} has no result and a second try does not fit ({used(root, a.tag)} of {a.cap} used)"
                        return None
            cmd = [sys.executable, str(root / "scripts" / "cb_run.py"), "--round", rid, "--arm", "none" if group == "none" else "evolved",
                   "--tokens", str(cap), "--batch-tokens", str(cap), "--run", f"{a.family}:{a.level}:{seed}"]
            if group != "none":
                cmd += ["--handoff", "--max-handoffs", str(NO_LIMIT_HANDOFFS), "--skills", str(root / GROUPS[group]), "--skills-id", group]
            if limit:
                cmd += ["--cost-limit", str(limit)]
            with (log / f"{rid}.log").open("a") as fh:
                fh.write("CMD " + " ".join(cmd) + "\n"); fh.flush()
                code = subprocess.call(cmd, cwd=str(root), stdout=fh, stderr=subprocess.STDOUT)
            have = [r for r in rows(d) if r["seed"] == seed]
            print(f"RUN {rid} seed {seed}: limit {limit}; exit code {code}; result {'yes' if have else 'NO'} (try {attempt}); used {used(root, a.tag)} of {a.cap}", flush=True)
            if have and not code:
                return have[-1]
            if have and code:                               # a result and a stop: void, critical, cost above the limit ...
                stop[0] = stop[0] or f"{rid} seed {seed}: the batch stopped (exit code {code}); see {log / (rid + '.log')}"
                return have[-1]
        stop[0] = stop[0] or f"{rid} seed {seed}: no result twice"
        return None

    def pool(jobs: list[tuple]) -> list:
        out: list = [None] * len(jobs)
        ths = []

        def work(i: int, j: tuple) -> None:
            try:
                out[i] = one(*j)
            finally:
                with lock:
                    flying[0] -= 1; flying_t[0] -= expected(j[5])
        for i, j in enumerate(jobs):
            while True:
                with lock:
                    room = a.cap - used(root, a.tag) - flying_t[0]
                    if stop[0]:
                        break
                    if flying[0] < WIDTH and (room >= expected(j[5]) or (root / "outputs" / "cb" / j[0] / "runs.jsonl").is_file()):
                        flying[0] += 1; flying_t[0] += expected(j[5])
                        t = threading.Thread(target=work, args=(i, j)); t.start(); ths.append(t)
                        break
                    if flying[0] == 0:
                        stop[0] = f"token cap: {used(root, a.tag)} of {a.cap} used; the next run is expected to use about {expected(j[5])}"
                        break
                time.sleep(10)
            if stop[0]:
                break
        for t in ths:
            t.join()
        return out

    free = pool([(f"{a.tag}-free-pi0-s{s}", "pi0", s, 0, a.free_tokens, None) for s in a.seeds])
    if stop[0] or any(r is None for r in free):
        print("STOPPED: " + (stop[0] or "no reference run")); return 1
    C = {}
    for s, r in zip(a.seeds, free):
        res = json.loads((root / "outputs" / "cb" / f"{a.tag}-free-pi0-s{s}" / r["run"] / "result.json").read_text())
        C[s] = float(res["cost"]["total"])
    (log / "plan.json").write_text(json.dumps({"commit": head, "family": a.family, "level": a.level, "C": C, "shares": SHARES,
                                               "limits": {f"{s}-{int(k * 100)}": round(k * C[s]) for s in a.seeds for k in SHARES}}, indent=1))
    print(f"C {json.dumps(C)}", flush=True)
    cells = [(k, s) for k in SHARES for s in a.seeds] if a.order == "share" else [(k, s) for s in a.seeds for k in SHARES]
    jobs = [(f"{a.tag}-{g}-{int(k * 100)}-s{s}", g, s, round(k * C[s]), a.run_tokens, k) for k, s in cells for g in GROUPS]
    pool(jobs)
    if stop[0]:
        print("STOPPED: " + stop[0]); return 1
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
