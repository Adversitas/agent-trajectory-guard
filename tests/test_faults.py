import random

import pytest

from trajguard import faults as F
from trajguard.env import MUTATING, RetailEnv, gold_hash, state_hash
from trajguard.tasks import load_tasks

TASKS = [t for t in load_tasks() if any(a["name"] in MUTATING for a in t["actions"])]


def _materialize(view: dict) -> dict:
    return {
        "orders": {k: view["orders"]._cur(k) for k in view["orders"].base},
        "users": {k: view["users"]._cur(k) for k in view["users"].base},
        "products": view["products"],
    }


@pytest.mark.parametrize("strategy", F.STRATEGIES)
def test_no_faults_means_every_episode_is_correct(strategy):
    for t in TASKS[:30]:
        ep = F.replay(t, F.gold_view(t), strategy, 0.0, seed=0)
        assert ep.outcome == "correct", (t["task_id"], ep.abort_reason)


_CAPTURED: dict = {}


class _Capture(RetailEnv):
    def __init__(self, data):
        super().__init__(data)
        _CAPTURED["env"] = self


def test_copy_on_read_comparison_matches_full_hash(monkeypatch):
    monkeypatch.setattr(F, "RetailEnv", _Capture)
    for t in TASKS[:15]:
        ep = F.replay(t, F.gold_view(t), "naive_retry", 0.6, seed=t["task_id"])
        full_ok = state_hash(_materialize(_CAPTURED["env"].data)) == gold_hash(t["actions"])
        assert full_ok == ep.state_ok


def _cancel_task():
    return next(
        t
        for t in TASKS
        if [a["name"] for a in t["actions"] if a["name"] in MUTATING] == ["cancel_pending_order"]
    )


class Scripted(random.Random):
    """First mutating call: fault after commit; every later draw: no fault."""

    def __new__(cls, draws):  # random.Random.__new__ would try to seed with ``draws`` on 3.10
        return super().__new__(cls, 0)

    def __init__(self, draws):
        super().__init__(0)
        self.draws = list(draws)

    def random(self):
        return self.draws.pop(0) if self.draws else 0.99


def test_lost_response_then_naive_retry_is_a_false_failure():
    t = _cancel_task()
    ep = F.replay(t, F.gold_view(t), "naive_retry", 0.5, seed=0, p_post=1.0, rng=Scripted([0.0, 0.0]))
    assert ep.faults_post == 1
    assert ep.state_ok and not ep.reported_ok
    assert ep.outcome == "false_failure"
    assert "retry" in ep.abort_reason


def test_safe_strategies_recover_from_lost_response():
    t = _cancel_task()
    for s in ("idempotency_key", "verify_then_retry"):
        ep = F.replay(t, F.gold_view(t), s, 0.5, seed=0, p_post=1.0, rng=Scripted([0.0, 0.0]))
        assert ep.outcome == "correct", s
    ep = F.replay(t, F.gold_view(t), "no_retry", 0.5, seed=0, p_post=1.0, rng=Scripted([0.0, 0.0]))
    assert ep.outcome in ("false_failure", "honest_failure")


def test_idempotency_key_deduplicates():
    env = RetailEnv(F.fresh_view())
    be = F.FaultyBackend(env, p_fault=0.0, rng=random.Random(0))
    oid = next(o for o, v in env.data["orders"].base.items() if v["status"] == "pending")
    kw = {"order_id": oid, "reason": "no longer needed"}
    first = be.call("cancel_pending_order", kw, key="k1")
    second = be.call("cancel_pending_order", kw, key="k1")
    assert first == second and not second.startswith("Error")
    assert be.call("cancel_pending_order", kw).startswith("Error")  # without key: rejected


def test_postcondition_detects_applied_change():
    data = F.fresh_view()
    env = RetailEnv(data)
    oid = next(o for o, v in data["orders"].base.items() if v["status"] == "pending")
    kw = {"order_id": oid, "reason": "ordered by mistake"}
    assert not F.postcondition(data, "cancel_pending_order", kw)
    env.call("cancel_pending_order", kw)
    assert F.postcondition(data, "cancel_pending_order", kw)
