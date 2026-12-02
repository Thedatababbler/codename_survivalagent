#!/usr/bin/env python3
"""Run sessions of the local stack. With a real backend this SPENDS the budget it is given; say the estimate first.

    uv run python scripts/lh_run.py --run <name> --arm fold_only --split dev --limit 20 --batch-budget 5000000
    uv run python scripts/lh_run.py --run <name> --arm both_fixed --split dev --chain 8 --order a --batch-budget 20000000

One session per question (single mode) or per chain (``--chain N``, order ``a`` or its shuffle ``b``). A session
that has a ``result.json`` is not run again; one that stopped half-way is taken up from its saved step, and the
ledger keeps what it had spent. ``--batch-budget`` (in cost: tokens x the prices of configs/prices.yaml; tokens when every price is 1) is one cap for every process that names the same ``--run``: it is
kept in a file under a lock, not handed out by hand. Before the first session the permissions and owners of the home directory, ``~/.ssh`` and the sealed directories are
recorded; after every session they are compared, and any change is CRITICAL and stops the batch (exit code 4).
The run stops at the first session that cannot go on (an
upstream error after every retry: exit code 3, run the same command again later) and when the batch cap is used up.

Roles, models and addresses come from configs/site.yaml; the settings of a run from configs/lh_run.yaml (``--set
key=value`` overrides one for this run and is recorded). Scoring is another stage: scripts/lh_judge.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orchestra.sandbox import breach, permwatch  # noqa: E402
from orchestra.sandbox.guard import require_sandbox  # noqa: E402
from survival import cost as COST  # noqa: E402
from survival.lh import bcp as BCP  # noqa: E402
from survival.lh.backends import Client, Ledger  # noqa: E402
from survival.lh.budget import BatchBudget  # noqa: E402
from survival.lh.session import Arm, Interrupted, Limits, Session  # noqa: E402

OUT = ROOT / "outputs" / "lh"


def sessions_of(ds: BCP.Dataset, a) -> list[tuple[str, list[str]]]:
    if a.chain:
        cs = BCP.chains(ds, a.split, a.chain, allow_test=a.allow_test)
        return [(f"{c['chain']}-{a.order}", c[a.order]) for c in cs][a.offset:a.offset + a.limit if a.limit else None]
    ids = BCP.split_ids(ds, a.split, allow_test=a.allow_test, purpose=f"run {a.run}")
    return [(f"q-{i}", [i]) for i in ids][a.offset:a.offset + a.limit if a.limit else None]


def run_session(name: str, ids: list[str], *, ds: BCP.Dataset, arm: Arm, out: Path, batch, over: dict, client_kw: dict | None = None,
                session_kw: dict | None = None) -> dict:
    """One session, taken up from its saved step when it has one. Returns its result (also written to disk)."""
    sdir = out / name
    done = sdir / "result.json"
    if done.is_file():
        return json.loads(done.read_text(encoding="utf-8"))
    lim = Limits.load(len(ids), **over)
    client = Client(Ledger(sdir / "ledger.jsonl"), **(client_kw or {}))
    s = Session(BCP.question_texts(ds, ids), arm=arm, lim=lim, client=client, out=sdir, index=ds.index, batch=batch, **(session_kw or {}))
    s.resume()
    res = s.run()
    scan = breach.scan_run(sdir, run_id=f"lh-{out.name}-{name}", input_search=True)
    res["breach"] = {k: scan.get(k) for k in ("void", "warning", "critical", "commands")}
    done.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--arm", required=True, help="a name under configs/lh_arms")
    ap.add_argument("--split", required=True, choices=BCP.SPLITS)
    ap.add_argument("--chain", type=int, default=0)
    ap.add_argument("--order", choices=("a", "b"), default="a")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--batch-budget", type=float, required=True, help="the cap of the batch, in cost (the unit of the price list)")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--set", action="append", default=[], help="key=value of configs/lh_run.yaml, for this run")
    ap.add_argument("--sealed")
    ap.add_argument("--corpus")
    a = ap.parse_args()
    require_sandbox("local run")
    ds = BCP.Dataset(Path(a.sealed), Path(a.corpus)) if a.sealed and a.corpus else BCP.default()
    arm = Arm.load(ROOT / "configs" / "lh_arms" / f"{a.arm}.yaml")
    over = {k: json.loads(v) for k, v in (x.split("=", 1) for x in a.set)}
    out = OUT / a.run / a.arm
    out.mkdir(parents=True, exist_ok=True)
    prices = COST.load()
    pfile = OUT / a.run / "prices.json"          # a batch keeps the price list it started with
    if pfile.is_file():
        COST.same_list(json.loads(pfile.read_text())["sha256"], prices, str(pfile))
    else:
        pfile.write_text(json.dumps({**prices.record(), "sources": prices.sources}, indent=1), encoding="utf-8")
    batch = BatchBudget(OUT / a.run / "batch.json", COST.units(a.batch_budget, "--batch-budget"))
    # the permissions and owners of the home directory, ~/.ssh and the sealed directories: recorded before the
    # first session of a batch, compared after every session; any change is CRITICAL and stops what would follow
    was = permwatch.stopped(OUT / a.run)
    if was:
        print(f"STOPPED: {OUT / a.run / permwatch.STOP_FILE} exists (permissions changed after {was['after']}); no run starts until the user has decided")
        return 4
    base = permwatch.baseline(OUT / a.run / "perm_baseline.json")
    scans, code = [], 0
    for name, ids in sessions_of(ds, a):
        left = batch.left()
        if left is not None and left <= 0:
            print("STOPPED: the batch cap is used up")
            code = 1
            break
        try:
            res = run_session(name, ids, ds=ds, arm=arm, out=out, batch=batch, over=over)
        except Interrupted as e:
            print(f"INTERRUPTED: {name}: {e}. Its state is saved; run the same command again to take it up.")
            code = 3
            break
        changed = permwatch.check(OUT / a.run, base, after=f"{a.arm}/{name}")
        if changed:
            print(f"CRITICAL: permissions or owners changed during {name}: {json.dumps(changed)}")
            print("STOPPED: nothing was changed back; report to the user")
            code = 4
            break
        scans.append(res["breach"])
        print(json.dumps({"session": name, "end": res["end"], "answered": sum(1 for q in res["questions"] if q["status"] == "answered"),
                          "questions": len(res["questions"]), "cost": res["cost"]["session"], "tokens": res["tokens"]["session"], "folds": res["counts"]["folds"],
                          "handoffs": res["counts"]["handoffs"], "truncations": res["counts"]["truncations"],
                          "warning": res["breach"]["warning"], "critical": res["breach"]["critical"]}), flush=True)
        if res["breach"]["void"]:
            print(f"STOPPED: session {name} is void")
            code = 1
            break
    rec = batch.record()
    print(json.dumps({"batch": {"limit": COST.shown(rec["limit"]), "used": COST.shown(rec["used"])}}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
