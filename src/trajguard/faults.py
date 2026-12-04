"""Ambiguous failures on state-changing tool calls, and four client retry strategies.

A mutating call can fail in two ways that look the same to the caller (a timeout):

* ``pre``  - the request never reached the backend: nothing was applied;
* ``post`` - the backend applied the change, then the response was lost.

The gold trajectory of each tau-bench task is replayed through a client strategy and
the final database is compared with the gold database. Read-only calls never fail here,
so every difference comes from how the client handles mutating calls.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field

from trajguard.env import MUTATING, TERMINATE, RetailEnv, load_data

STRATEGIES = ("no_retry", "naive_retry", "idempotency_key", "verify_then_retry")


class CopyOnRead(dict):
    """A table view that deep-copies a record the first time it is read.

    Replaying thousands of episodes with a full 2.3 MB database copy each is slow; with
    this view an episode only copies the few records it touches, and two databases can be
    compared on the touched records alone (every other record is the shared original).
    """

    def __init__(self, base: dict) -> None:
        super().__init__()
        self.base = base

    def __getitem__(self, key):
        if not dict.__contains__(self, key):
            dict.__setitem__(self, key, copy.deepcopy(self.base[key]))
        return dict.__getitem__(self, key)

    def get(self, key, default=None):
        return self[key] if key in self else default

    def __contains__(self, key) -> bool:
        return key in self.base

    # Iteration is read-only in every tool (user lookup by email / name+zip), so it can
    # return the current record without copying it.
    def _cur(self, key):
        return dict.__getitem__(self, key) if dict.__contains__(self, key) else self.base[key]

    def __iter__(self):
        return iter(self.base)

    def __len__(self) -> int:
        return len(self.base)

    def keys(self):
        return self.base.keys()

    def items(self):
        return [(k, self._cur(k)) for k in self.base]

    def values(self):
        return [self._cur(k) for k in self.base]

    def touched(self) -> set:
        return set(dict.keys(self))


_BASE: dict | None = None


def fresh_view() -> dict:
    global _BASE
    if _BASE is None:
        _BASE = load_data()
    return {
        "orders": CopyOnRead(_BASE["orders"]),
        "users": CopyOnRead(_BASE["users"]),
        "products": _BASE["products"],
    }


def same_state(a: dict, b: dict) -> bool:
    """Equality of two copy-on-read databases built on the same base."""
    for table in ("orders", "users"):
        ta, tb = a[table], b[table]
        for k in ta.touched() | tb.touched():
            if ta[k] != tb[k]:
                return False
    return True


def gold_view(task: dict) -> dict:
    data = fresh_view()
    env = RetailEnv(data)
    for a in task["actions"]:
        if a["name"] not in TERMINATE:
            env.call(a["name"], a["kwargs"])
    return data


class Timeout(Exception):
    """The caller cannot tell whether the call was applied."""


@dataclass
class FaultyBackend:
    env: RetailEnv
    p_fault: float
    rng: random.Random
    p_post: float = 0.5  # share of faults that happen after the commit
    idem_store: dict = field(default_factory=dict)
    calls: int = 0
    faults: dict = field(default_factory=lambda: {"pre": 0, "post": 0})

    def call(self, name: str, kwargs: dict, key: str | None = None) -> str:
        self.calls += 1
        if name not in MUTATING:
            return self.env.call(name, kwargs)
        fault = None
        if self.rng.random() < self.p_fault:
            fault = "post" if self.rng.random() < self.p_post else "pre"
            self.faults[fault] += 1
        if fault == "pre":
            raise Timeout(name)
        if key is not None and key in self.idem_store:
            out = self.idem_store[key]  # deduplicated: not applied twice
        else:
            out = self.env.call(name, kwargs)
            if key is not None:
                self.idem_store[key] = out
        if fault == "post":
            raise Timeout(name)
        return out


def postcondition(data: dict, name: str, kw: dict) -> bool:
    """What a careful client can check by reading the record after a timeout."""
    if name == "modify_user_address":
        addr = data["users"].get(kw["user_id"], {}).get("address", {})
        return all(addr.get(k) == kw[k] for k in ("address1", "address2", "city", "state", "country", "zip"))
    order = data["orders"].get(kw.get("order_id"), {})
    status = order.get("status")
    if name == "cancel_pending_order":
        return status == "cancelled"
    if name == "exchange_delivered_order_items":
        return status == "exchange requested"
    if name == "return_delivered_order_items":
        return status == "return requested"
    if name == "modify_pending_order_items":
        return status == "pending (item modified)"
    if name == "modify_pending_order_address":
        addr = order.get("address", {})
        return all(addr.get(k) == kw[k] for k in ("address1", "address2", "city", "state", "country", "zip"))
    if name == "modify_pending_order_payment":
        hist = order.get("payment_history", [])
        return len(hist) >= 3 and hist[-2]["payment_method_id"] == kw["payment_method_id"]
    raise ValueError(name)


@dataclass
class Episode:
    task_id: int
    strategy: str
    state_ok: bool
    reported_ok: bool
    calls: int
    n_mut: int
    faults_pre: int
    faults_post: int
    abort_reason: str = ""

    @property
    def outcome(self) -> str:
        if self.state_ok and self.reported_ok:
            return "correct"
        if self.state_ok:
            return "false_failure"
        if self.reported_ok:
            return "silent_corruption"
        return "honest_failure"


def replay(
    task: dict,
    gold: dict,
    strategy: str,
    p_fault: float,
    seed: int,
    max_attempts: int = 3,
    p_post: float = 0.5,
    rng: random.Random | None = None,
) -> Episode:
    """Replay the gold actions of ``task`` through ``strategy``; compare with ``gold``.

    ``gold`` is the database after a fault-free replay (see :func:`gold_view`).
    """
    if strategy not in STRATEGIES:
        raise ValueError(strategy)
    env = RetailEnv(fresh_view())
    be = FaultyBackend(env, p_fault, rng or random.Random(seed), p_post=p_post)
    aborted = ""
    n_mut = 0
    for step, a in enumerate(task["actions"]):
        name, kw = a["name"], a["kwargs"]
        if name in TERMINATE:
            continue
        if name not in MUTATING:
            be.call(name, kw)
            continue
        n_mut += 1
        key = f"t{task['task_id']}-s{step}" if strategy == "idempotency_key" else None
        done = False
        for attempt in range(max_attempts):
            try:
                out = be.call(name, kw, key=key)
            except Timeout:
                if strategy == "no_retry":
                    aborted = f"timeout on {name}"
                    break
                if strategy == "verify_then_retry":
                    be.calls += 1  # the read used for the check
                    if postcondition(env.data, name, kw):
                        done = True
                        break
                continue
            if out.startswith("Error") and attempt > 0:
                # The retry was rejected, typically because the first attempt had been
                # applied (the order is no longer pending/delivered). The client cannot
                # tell, so it reports a failure.
                aborted = f"{name} retry: {out}"
                break
            # A business error on the first attempt is part of the gold trajectory itself
            # (tau-bench gold agents sometimes try an action the backend rejects).
            done = True
            break
        if not done:
            aborted = aborted or f"{max_attempts} timeouts on {name}"
            break
    return Episode(
        task_id=task["task_id"],
        strategy=strategy,
        state_ok=same_state(env.data, gold),
        reported_ok=not aborted,
        calls=be.calls,
        n_mut=n_mut,
        faults_pre=be.faults["pre"],
        faults_post=be.faults["post"],
        abort_reason=aborted,
    )
