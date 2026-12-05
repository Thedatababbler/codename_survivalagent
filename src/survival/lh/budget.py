"""Hard token budgets (user decision 2026-12-02, item 4).

A budget is a limit and what was booked against it; budgets nest (sub-agent -> question -> session -> batch) and a
booking counts on every level above. Before a model call the caller *reserves* the input plus the largest output it
will accept; the reservation is refused when any level cannot hold it, and then the call is not made. After the call
the reservation is *settled* to what was really used, which can never be more than what was reserved. So no level is
ever above its limit, whatever happens in between. The one exception is a call whose reply the caller cannot cap
(``settle(..., over=True)``, 2026-12-05): its real cost is booked in full, the level may stand above its limit by
that one excess, and nothing more can be reserved on it.

The top level of a batch is a file (``BatchBudget``): several processes book against it under a file lock, so the
cap of a batch is kept by the program and not by handing out shares by hand.
"""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
from typing import Any


class BudgetError(RuntimeError):
    """A booking that would break a limit (a bug in the caller: every booking must be reserved first)."""


class Budget:
    def __init__(self, name: str, limit: int | None, parent: "Budget | None" = None):
        self.name, self.limit, self.parent = name, (None if limit is None else int(limit)), parent
        self.used = 0
        self.reserved = 0

    # ------------------------------------------------------------------ figures
    def own_left(self) -> int | None:
        return None if self.limit is None else self.limit - self.used - self.reserved

    def left(self) -> int | None:
        """What can still be booked here: the smallest of this level's and every level's above (None: no limit)."""
        vals = [v for v in (self.own_left(), self.parent.left() if self.parent else None) if v is not None]
        return min(vals) if vals else None

    def share_used(self) -> float:
        return 0.0 if not self.limit else min(1.0, self.used / self.limit)

    def chain(self) -> list["Budget"]:
        return [self, *(self.parent.chain() if self.parent else [])]

    # ------------------------------------------------------------------ booking
    def reserve(self, n: int) -> bool:
        n = int(n)
        if n < 0:
            raise BudgetError("a negative reservation")
        done: list[Budget] = []
        for b in self.chain():
            if not b._reserve(n):
                for d in done:
                    d._release(n)
                return False
            done.append(b)
        return True

    def settle(self, reserved: int, actual: int, over: bool = False) -> None:
        """``over`` (2026-12-05): the caller could not hold the reply to what it reserved (a model call whose reply
        length is not capped). The real figure is booked all the same, so a level can then stand above its limit by
        that one excess -- and refuses every reservation from there on. Without ``over`` such a booking is a bug."""
        reserved, actual = int(reserved), int(actual)
        if actual < 0 or (actual > reserved and not over):
            raise BudgetError(f"{self.name}: {actual} tokens booked against a reservation of {reserved}")
        for b in self.chain():
            b._settle(reserved, actual, over)

    def restore(self, used: int) -> None:
        """Set this level's own figure when a run is taken up again (from the ledger; the levels above have their own)."""
        self.used, self.reserved = int(used), 0

    def _reserve(self, n: int) -> bool:
        if self.limit is not None and self.used + self.reserved + n > self.limit:
            return False
        self.reserved += n
        return True

    def _release(self, n: int) -> None:
        self.reserved -= n

    def _settle(self, reserved: int, actual: int, over: bool = False) -> None:
        self.reserved -= reserved
        self.used += actual
        if self.limit is not None and self.used > self.limit and not (over and actual > reserved):
            raise BudgetError(f"{self.name}: {self.used} of {self.limit} tokens")

    def record(self) -> dict[str, Any]:
        return {"name": self.name, "limit": self.limit, "used": self.used}


class BatchBudget(Budget):
    """The cap of a batch of processes: a JSON file ``{"limit", "used", "reserved": {holder: n}}`` under a lock.
    A holder that died leaves its reservation behind; ``reclaim`` (called when a process starts) drops the
    reservations of holders that no longer exist."""

    def __init__(self, path: Path | str, limit: int | None = None, holder: str | None = None):
        super().__init__("batch", limit, None)
        self.path = Path(path)
        self.holder = holder or f"pid{os.getpid()}"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._locked() as st:
            if st.get("limit") is None:
                if limit is None:
                    raise BudgetError(f"{self.path}: the batch has no limit yet and none was given")
                st["limit"] = int(limit)
            elif limit is not None and int(limit) != int(st["limit"]):
                raise BudgetError(f"{self.path}: the batch limit is {st['limit']}, not {limit}")
            self.limit = int(st["limit"])
        self.reclaim()

    class _Lock:
        def __init__(self, path: Path):
            self.path = path

        def __enter__(self) -> dict[str, Any]:
            self.fh = open(self.path, "a+", encoding="utf-8")
            fcntl.flock(self.fh, fcntl.LOCK_EX)
            self.fh.seek(0)
            raw = self.fh.read().strip()
            self.state = json.loads(raw) if raw else {"limit": None, "used": 0, "reserved": {}}
            return self.state

        def __exit__(self, *exc: Any) -> None:
            if exc[0] is None:
                self.fh.seek(0)
                self.fh.truncate()
                self.fh.write(json.dumps(self.state))
                self.fh.flush()
                os.fsync(self.fh.fileno())
            fcntl.flock(self.fh, fcntl.LOCK_UN)
            self.fh.close()

    def _locked(self) -> "BatchBudget._Lock":
        return BatchBudget._Lock(self.path)

    def reclaim(self) -> None:
        with self._locked() as st:
            for h in list(st["reserved"]):
                pid = int(h[3:]) if h.startswith("pid") and h[3:].isdigit() else None
                if pid is not None and pid != os.getpid() and not os.path.exists(f"/proc/{pid}"):
                    del st["reserved"][h]

    def own_left(self) -> int | None:
        with self._locked() as st:
            self.used = int(st["used"])
            return int(st["limit"]) - int(st["used"]) - sum(int(v) for v in st["reserved"].values())

    def _reserve(self, n: int) -> bool:
        with self._locked() as st:
            if int(st["used"]) + sum(int(v) for v in st["reserved"].values()) + n > int(st["limit"]):
                return False
            st["reserved"][self.holder] = int(st["reserved"].get(self.holder, 0)) + n
            return True

    def _release(self, n: int) -> None:
        with self._locked() as st:
            st["reserved"][self.holder] = max(0, int(st["reserved"].get(self.holder, 0)) - n)

    def _settle(self, reserved: int, actual: int, over: bool = False) -> None:   # the cap of a batch is never run over
        with self._locked() as st:
            st["reserved"][self.holder] = max(0, int(st["reserved"].get(self.holder, 0)) - reserved)
            st["used"] = int(st["used"]) + actual
            self.used = int(st["used"])
            if st["used"] > st["limit"]:
                raise BudgetError(f"batch: {st['used']} of {st['limit']} tokens")

    def restore(self, used: int) -> None:      # the file is the truth of a batch; a resumed process adds nothing twice
        return None

    def record(self) -> dict[str, Any]:
        with self._locked() as st:
            return {"name": "batch", "limit": int(st["limit"]), "used": int(st["used"])}
