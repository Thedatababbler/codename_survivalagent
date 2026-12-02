"""The price list and the one rule of cost (user decision 2026-12-02, "成本记账").

    cost of a model call = input tokens x the model's input price + output tokens x the model's output price

Every model call is booked by this rule, whoever makes it (executor, sub-agent, a summary); there is no other rule
for a handoff. The token numbers are the program's own counts, never the server's. An evolver's calls are recorded
apart and belong to no task budget.

The price list is a file (``configs/prices.yaml`` unless the site configuration names another): one pair of prices
per model, with where each came from. It is fixed before an experiment starts; its sha256 is written into every
record, and a batch or an evolution that finds another hash than the one it started with refuses to go on (a changed
list is another experiment).

Units. A price is a number per token in whatever unit the file states; a cost is tokens x price in that unit. With
every price 1 a cost is a token count, and every budget behaves exactly as a token budget. Inside the program a cost
is a whole number of ``1 / SCALE`` of the unit, so that reserving and settling are exact; a price with more than
four decimals is refused.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "configs" / "prices.yaml"
SCALE = 10_000


class PriceError(RuntimeError):
    """The price list cannot be used, or a model has no price (a run does not start)."""


def units(value: Any, what: str = "a price") -> int:
    """A number of the unit as a whole number of 1/SCALE."""
    try:
        d = Decimal(str(value)) * SCALE
    except (InvalidOperation, ValueError):
        raise PriceError(f"{what}: {value!r} is not a number") from None
    if d != d.to_integral_value() or d < 0:
        raise PriceError(f"{what}: {value!r} must be a number >= 0 with at most four decimals")
    return int(d)


def shown(u: int | None) -> int | float | None:
    """Scaled units as a number of the unit (a whole number when it is one)."""
    if u is None:
        return None
    return u // SCALE if u % SCALE == 0 else round(u / SCALE, 4)


@dataclass
class Prices:
    table: dict[str, tuple[int, int]]                 # model -> (input, output), scaled
    sha256: str = ""
    unit: str = ""
    sources: dict[str, str] = field(default_factory=dict)
    path: str = ""

    def has(self, model: str) -> bool:
        return model in self.table

    def of(self, model: str) -> tuple[int, int]:
        if model not in self.table:
            raise PriceError(f"the price list{' ' + self.path if self.path else ''} has no price for the model {model!r}; "
                             "prices are the user's to confirm before an experiment")
        return self.table[model]

    def cost(self, model: str, n_in: int, n_out: int) -> int:
        """Scaled units of one call."""
        pi, po = self.of(model)
        return int(n_in) * pi + int(n_out) * po

    def public(self, models: list[str] | None = None) -> dict[str, Any]:
        """What a record, a function's state and an evolver may read."""
        names = sorted(self.table) if models is None else [m for m in models if m in self.table]
        return {m: {"input": shown(self.table[m][0]), "output": shown(self.table[m][1])} for m in names}

    def record(self) -> dict[str, Any]:
        return {"sha256": self.sha256, "unit": self.unit, "models": self.public()}


def uniform(models: list[str], price: Any = 1) -> Prices:
    """Every model at one price (the positive controls; with 1 a cost is a token count)."""
    u = units(price)
    return Prices({m: (u, u) for m in models}, sha256=f"uniform:{price}", unit="tokens" if u == SCALE else f"{price} per token")


def load(path: Path | str | None = None) -> Prices:
    """The price list of the file. An entry needs ``input``, ``output`` and a non-empty ``source``."""
    if path is None:
        from orchestra import site as SITE
        try:
            path = SITE.get_path("model.prices_file")
        except Exception:  # noqa: BLE001 - the key is optional; the default file is the list
            path = DEFAULT
    path = Path(path)
    if not path.is_file():
        raise PriceError(f"{path}: no price list")
    data = path.read_bytes()
    d = yaml.safe_load(data.decode("utf-8")) or {}
    table: dict[str, tuple[int, int]] = {}
    sources: dict[str, str] = {}
    for model, row in (d.get("models") or {}).items():
        if not isinstance(row, dict) or not str(row.get("source") or "").strip():
            raise PriceError(f"{path}: {model}: an entry needs input, output and where the prices come from (source)")
        table[str(model)] = (units(row.get("input"), f"{model}: input"), units(row.get("output"), f"{model}: output"))
        sources[str(model)] = str(row["source"]).strip()
    return Prices(table, sha256=hashlib.sha256(data).hexdigest(), unit=str(d.get("unit") or ""), sources=sources, path=str(path))


def same_list(recorded: str, prices: Prices, where: str) -> None:
    """A batch or an evolution keeps the list it started with."""
    if recorded and recorded != prices.sha256:
        raise PriceError(f"{where}: started with the price list {recorded[:16]}, now it is {prices.sha256[:16]}. A changed "
                         "list is another experiment: start a new run name (and record why)")


class Book:
    """What a run's model calls cost, by role and by model: the program's own token counts and the price list.
    A model without a price is listed (``unpriced``) and its calls carry no cost: the run is recorded all the same,
    but an experiment that compares costs does not start with such a model."""

    def __init__(self, prices: Prices | None):
        self.prices = prices
        self.rows: dict[tuple[str, str], list[int]] = {}       # (role, model) -> [calls, input, output]

    def add(self, role: str, model: str, n_in: int, n_out: int, calls: int = 1) -> None:
        r = self.rows.setdefault((role, model), [0, 0, 0])
        r[0] += calls
        r[1] += int(n_in)
        r[2] += int(n_out)

    def units(self, role: str | None = None) -> int:
        if self.prices is None:
            return 0
        return sum(self.prices.cost(m, r[1], r[2]) for (ro, m), r in self.rows.items() if self.prices.has(m) and role in (None, ro))

    def record(self) -> dict[str, Any]:
        def one(keys: list[tuple[str, str]]) -> dict[str, Any]:
            priced = self.prices is not None and all(self.prices.has(m) for _, m in keys)
            return {"calls": sum(self.rows[k][0] for k in keys), "input_tokens": sum(self.rows[k][1] for k in keys),
                    "output_tokens": sum(self.rows[k][2] for k in keys),
                    "cost": shown(sum(self.prices.cost(k[1], self.rows[k][1], self.rows[k][2]) for k in keys)) if priced else None}
        roles = sorted({k[0] for k in self.rows})
        models = sorted({k[1] for k in self.rows})
        unpriced = [m for m in models if self.prices is None or not self.prices.has(m)]
        return {"total": None if unpriced else shown(self.units()), "by_role": {r: one([k for k in self.rows if k[0] == r]) for r in roles},
                "by_model": {m: one([k for k in self.rows if k[1] == m]) for m in models}, "unpriced": unpriced,
                "prices": None if self.prices is None else {"sha256": self.prices.sha256, "unit": self.prices.unit,
                                                           "models": self.prices.public(models)},
                "counted_with": "the program's own counter (o200k_base, uncalibrated), not the server's figures"}
