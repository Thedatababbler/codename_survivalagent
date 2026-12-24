#!/usr/bin/env python3
"""Positive control of e11's test (configs/cb_test_e11.json; docs/CONTEXTBENCH.md section 41.6). Spends nothing."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import cb_test_e10 as T  # noqa: E402

FAILS: list[str] = []
N = [0]


def ok(name: str, cond: bool, detail: str = "") -> None:
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else f"  [{detail}]"))
    if not cond:
        FAILS.append(name)


def tree_hash(d: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in d.rglob("*") if p.is_file()):
        h.update(str(f.relative_to(d)).encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


def main() -> int:
    cfg = json.loads((ROOT / "configs" / "cb_test_e11.json").read_text())
    son = json.loads((ROOT / "configs" / "cb_test_e10s.json").read_text())
    T.check(cfg)
    T.set_reuse(cfg)
    ok("levels t100, LI2400, KI2000, each exactly as in the Sonnet test", list(cfg["levels"]) == ["t100", "LI2400", "KI2000"]
       and all(cfg["levels"][k] == son["levels"][k] for k in cfg["levels"]))
    same = ("models", "tiers", "calibration_reps", "reps_of_repeated", "unlimited_cost", "max_handoffs", "quota_probe_seconds", "fail_in_a_row")
    ok("models, limits, repeats and rules as in the Sonnet test", all(cfg[k] == son[k] for k in same))
    ok("cap 100,000,000", T.cap_of(cfg) == 100_000_000)
    ok("pi0, none, g04s are the Sonnet test's groups and reused from it", cfg["groups"][:3] == son["groups"]
       and cfg["reuse"] == {"out": "outputs/cb_test/e10stest", "groups": ["pi0", "none", "g04s"]})
    ok("candidates: the three e11 versions, each on its own kind", cfg["candidates"] == ["e11Bg01", "e11Cg02", "e11Dg02"]
       and {g["name"]: g.get("kinds") for g in cfg["groups"][3:]} == {"e11Bg01": ["B"], "e11Cg02": ["C"], "e11Dg02": ["D"]})
    cal, main_jobs = T.plan(cfg)
    mine = [j for j in main_jobs if j["group"] not in T._HOME]
    kind = {lv: x["kind"] for lv, x in cfg["levels"].items()}
    ok("an e11 version runs only its own kind", all(kind[j["level"]] == j["group"][3] for j in mine))
    ok("each e11 version: 4 instances x 2 limits + 1 repeated x 2 limits x 2 more = 12 runs; 36 in all",
       len(mine) == 36 and all(sum(1 for j in mine if j["group"] == g) == 12 for g in cfg["candidates"]), str(len(mine)))
    ok("the reused groups and pi0's calibration are read from the Sonnet test's rounds",
       T.round_id(Path("/x/e11test"), "pi0", "t100", "C", 4101) == "e10stest-pi0-t100__C-s4101"
       and T.round_id(Path("/x/e11test"), "g04s", "LI2400", "T", 4102) == "e10stest-g04s-LI2400__T-s4102"
       and T.round_id(Path("/x/e11test"), "e11Cg02", "LI2400", "T", 4102) == "e11test-e11Cg02-LI2400__T-s4102")
    bad = {**cfg, "candidates": ["g04s"]}
    try:
        T.check(bad)
        ok("a reused group cannot be a candidate", False)
    except SystemExit:
        ok("a reused group cannot be a candidate", True)
    try:
        T.check({**cfg, "groups": [*cfg["groups"][:3], {**cfg["groups"][3], "kinds": ["A"]}, *cfg["groups"][4:]]})
        ok("a group's kinds must be the test's", False)
    except SystemExit:
        ok("a group's kinds must be the test's", True)
    run_dir = Path("/root/projects/survival-test/outputs/cb_evo")
    for L, g in (("B", "g01"), ("C", "g02"), ("D", "g02")):
        src = run_dir / f"e11{L}" / "combos" / g
        ok(f"e11{L} {g} = the line's combination {g}, byte for byte", not src.is_dir() or tree_hash(src) == tree_hash(ROOT / "configs" / f"cb_skills_e11{L}_{g}"))
    from survival import cb_policy as POLICY
    from survival.skills import load_skillset
    for g in cfg["groups"][3:]:
        POLICY.functions_of(load_skillset(ROOT / g["skills"]))
    ok("the three skill sets load", True)
    # report on runs made by hand: reused groups read from the earlier test, candidates paired with them
    with tempfile.TemporaryDirectory() as tmp:
        from survival import cb_run as RUN
        old = RUN.OUT
        RUN.OUT = Path(tmp)
        try:
            o = Path(tmp) / "e11test"
            o.mkdir()
            small = {**cfg, "levels": {"t100": {**cfg["levels"]["t100"], "seeds": [4101, 4102], "repeat": []}}, "candidates": ["e11Bg01"],
                     "groups": [*cfg["groups"][:4]]}
            T.set_reuse(small)
            score = {"pi0": 0.5, "none": 0.2, "g04s": 0.5, "e11Bg01": 0.7}
            i = 0
            for g, tier, sd in [("pi0", "C", 4101), ("pi0", "C", 4101), ("pi0", "C", 4102), ("pi0", "C", 4102),
                                *[(g, t, sd) for g in score for t in ("W", "T") for sd in (4101, 4102)]]:
                i += 1
                d = Path(tmp) / T.round_id(o, g, "t100", tier, sd)
                (d / f"r{i:012d}").mkdir(parents=True)
                (d / f"r{i:012d}" / "result.json").write_text(json.dumps({
                    "reward": 1.0 if tier == "C" else score[g], "ops_delivered": 50, "ops_total": 100, "cost": {"total": 1000.0}, "counts": {"compactions": 3},
                    "constraints": {"cost_limit": 1e9 if tier == "C" else 3000.0, "cost_exhausted": False},
                    "models": {"executor": "claude-sonnet-5-5", "summary": "claude-sonnet-5-5"}, "branches": {}}))
                (d / f"r{i:012d}" / "ledger.json").write_text(json.dumps({"state": {"used": 10}, "events": []}))
                with (d / "runs.jsonl").open("a") as fh:
                    fh.write(json.dumps({"run": f"r{i:012d}", "seed": sd, "prompt_tokens": 10}) + "\n")
            rep = T.report(small, o)
            ok("C from the reused pi0 runs", rep["C"] == {"t100": {"4101": 1000.0, "4102": 1000.0}})
            p = rep["paired"]["e11Bg01"]
            ok("the e11 version against pi0 and g04s: +0.2 on each of 4 units", p["pi0"]["all"]["mean"] == 0.2 and p["pi0"]["all"]["n"] == 4
               and p["g04s"]["all"]["mean"] == 0.2)
            ok("the tokens used count only this test's runs (8 x 10), not the reused ones", rep["prompt_tokens_used"] == 40, str(rep["prompt_tokens_used"]))
            T.set_reuse(cfg)
            cal2, main2 = T.plan(small)
            ok("with the reused runs present, nothing of pi0, none, g04s is left to run",
               all(T.have(o, j) >= j["n"] for j in cal2 + main2 if j["group"] in T._HOME))
        finally:
            RUN.OUT = old
    # the earlier tests are unchanged: no reuse, every group on every kind
    T.set_reuse(json.loads((ROOT / "configs" / "cb_test_e10s.json").read_text()))
    sc, sm = T.plan(son)
    ok("the Sonnet test's plan is unchanged (36 + 156) and nothing is reused there", len(sc) == 36 and len(sm) == 156 and not T._HOME)
    print(f"{N[0] - len(FAILS)}/{N[0]} passed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
