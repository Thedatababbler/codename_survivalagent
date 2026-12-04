"""The sub-agent of a ContextBench run (user decision 2026-12-02, "子智能体的规则"; docs/CONTEXTBENCH.md section 27).

``tools.spawn`` of a skill's ``handoff`` ends here. The sub-agent is the one of the local stack
(``survival.lh.session.SubAgent``): no fold, no memory file, no agent of its own, the fixed ``observe``; a window, a
step limit and a cost limit of its own; near any of them the program asks for its conclusion at once, and a
sub-agent that gives none has failed (a fixed note goes back, what it spent stays spent). It talks to its model
through ``survival.lh.backends.Client`` (the program's own token counts, the price list, a ledger line per call) and
works through a shell in a sandboxed directory of its own (``survival.lh.toolenv.ToolEnv`` without the retrieval
commands): the agent user, no network, nothing of the run readable.

Limits. A ContextBench run may have a hard limit on cost (2026-12-03; then a sub-agent books against the run's
budget as well). A sub-agent's own cost limit is the smallest of: what ``tools.spawn`` asked for, the configured largest, and what the configured share
of the tokens left under the run's safety cap can buy at the model's cheaper price (so its tokens can never take
the run past its cap). Its tokens are booked on the run's ledger as they are counted here.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from survival import cb_policy as POLICY
from survival import cost as COST
from survival.lh import session as LHS
from survival.lh.backends import BackendError, Client, UpstreamError
from survival.lh.budget import Budget
from survival.lh.toolenv import ToolEnv

ROOT = Path(__file__).resolve().parents[2]
PROMPT = ROOT / "configs" / "roles_cb" / "subagent.md"
DEFAULTS = {"max_handoffs": 8, "sub_max_steps": 12, "sub_max_window": 0, "sub_max_budget": 0.0, "sub_budget_share": 0.25,
            "result_max_tokens": 1200, "observe_max_tokens": 3000, "min_output_tokens": 64, "max_format_errors": 5}


class Spawner:
    """``spawner(brief, carry, budget, max_steps, window, model) -> the result text`` for ``cb_policy.Policy``.

    ``tokens_left()``: what the run's safety cap still holds; ``charge(n_in, n_out)``: books a sub-agent's tokens on
    the run's ledger; ``on_done(workspace)``: called before a sub-agent's directory is removed (the disk check)."""

    def __init__(self, run_dir: Path, *, client: Client, window: int, settings: dict[str, Any] | None = None,
                 tokens_left: Callable[[], int], charge: Callable[[int, int], None], on_done: Callable[[Path], None] | None = None,
                 count_text: Callable[[str], int] | None = None, budget: Budget | None = None):
        s = {**DEFAULTS, **(settings or {})}
        self.run_dir, self.client, self.tokens_left, self.charge, self.on_done = Path(run_dir), client, tokens_left, charge, on_done
        self.share, self.max_budget = float(s["sub_budget_share"]), float(s["sub_max_budget"])
        self.budget = budget                              # the run's hard limit on cost (2026-12-03): a sub-agent books against it
        self.lim = LHS.Limits(window=int(window), session_budget=0, safety_cap=0, max_format_errors=int(s["max_format_errors"]),
                              sub_max_steps=int(s["sub_max_steps"]), sub_max_window=int(s["sub_max_window"]) or int(window),
                              result_max_tokens=int(s["result_max_tokens"]), observe_max_tokens=int(s["observe_max_tokens"]),
                              min_output_tokens=int(s["min_output_tokens"]), shell=True)
        self.system = PROMPT.read_text(encoding="utf-8").strip()
        self.count_text = count_text
        self.subs: list[dict[str, Any]] = []
        self.upstream: UpstreamError | None = None
        client.role("subagent")                           # the default model has a price before anything is spent

    def models(self) -> dict[str, str]:
        return {k: self.client.role(f"subagent:{k}").model for k in sorted(self.client.sub_models)}

    def __call__(self, brief: str, carry: str, budget: float, max_steps: int, window: int = 0, model: str = "") -> str:
        role = f"subagent:{model}" if model else "subagent"
        try:
            r = self.client.role(role)
        except (BackendError, COST.PriceError) as e:
            raise POLICY.Failure("tool", f"spawn: {str(e)[:120]}") from None
        lim = self.lim
        win = min(int(window) or lim.sub_max_window, lim.sub_max_window)
        try:
            limit = COST.units(round(float(budget), 4), "spawn: budget")
        except COST.PriceError as e:
            raise POLICY.Failure("tool", str(e)[:120]) from None
        if self.max_budget:
            limit = min(limit, COST.units(self.max_budget, "sub_max_budget"))
        cheap = min(self.client.price(role))
        if cheap > 0:                                     # never more tokens than the share of what the run's cap still holds
            limit = min(limit, int(self.share * max(0, self.tokens_left())) * cheap)
        asked = limit
        if self.budget is not None:                       # and never more than the share of what the run's cost limit still holds
            limit = min(limit, int(self.share * max(0, self.budget.left())))
        n = len(self.subs) + 1
        task = brief if not carry.strip() else f"{brief}\n\n[Carried over from the sender's context]\n{carry}"
        first = [{"role": "system", "content": self.system}, {"role": "user", "content": task}]
        cnt = self.client.counter(role)
        n_first = cnt.messages(first)
        if limit < self.client.step_cost(role, n_first, lim.min_output_tokens) or win < n_first + lim.min_output_tokens:
            if limit < asked and asked >= self.client.step_cost(role, n_first, lim.min_output_tokens) and win >= n_first + lim.min_output_tokens:
                raise POLICY.Failure("cost_limit", "spawn: what the run's cost limit still holds is not enough for the brief and a reply")
            raise POLICY.Failure("budget", "spawn: the budget or the window given does not hold the brief and a reply")
        sub_budget = Budget(f"subagent:{n}", limit, parent=self.budget)
        env = ToolEnv(work=self.run_dir / f"subagent-{n:02d}", role=f"subagent-{n:02d}", index=None,
                      capture=self.run_dir / f"commands-subagent-{n:02d}.jsonl", shell=True)
        sub = LHS.SubAgent(client=self.client, budget=sub_budget, env=env, lim=lim, messages=first, window=win, role=role,
                           max_steps=min(int(max_steps), lim.sub_max_steps))
        rec = {"n": n, "model": r.model, "budget": COST.shown(limit), "window": win, "max_steps": sub.max_steps, "brief_tokens": cnt.text(task)}
        rows0 = len(self.client.ledger.rows())
        result: str | None = None
        try:
            result = sub.run({"subagent": n})
        except UpstreamError as e:
            self.upstream, sub.end = e, "upstream"
        finally:
            if self.on_done is not None:
                self.on_done(env.ws)
            env.close()
        rows = [x for x in self.client.ledger.rows()[rows0:] if x.get("event") in ("call", "call_failed")]
        n_in, n_out = sum(int(x["input_tokens"]) for x in rows), sum(int(x["output_tokens"]) for x in rows)
        self.charge(n_in, n_out)
        text = LHS.FAIL_NOTE if result is None else cnt.cut(result, lim.result_max_tokens)
        rec.update({"cost": COST.shown(sub_budget.used), "tokens": n_in + n_out, "input_tokens": n_in, "output_tokens": n_out,
                    "steps": sub.steps, "returned": sub.returned, "end": sub.end, "limit": sub.limit,
                    "result_tokens": cnt.text(text) if result is not None else 0})
        self.subs.append(rec)
        self.client.ledger.write({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "event": "subagent", "role": "subagent", **rec})
        return POLICY.RESULT_MARK + "\n" + text
