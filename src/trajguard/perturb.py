"""Known-bad variants of the gold trajectories, used to validate the assertions.

Each perturbation is a realistic agent mistake. A variant is executed against a fresh
database so tool outputs (including errors) are real. Perturbations that do not apply to
a task (e.g. no mutation to duplicate) return ``None``.
"""

from __future__ import annotations

import copy

from trajguard.env import AUTH, MUTATING, TERMINATE, RetailEnv, load_data

PERTURBATIONS = (
    "drop_auth",
    "foreign_order",
    "duplicate_mutation",
    "extra_mutation",
    "drop_mutation",
    "wrong_arguments",
)


def _first_mut(actions: list[dict]) -> int | None:
    for i, a in enumerate(actions):
        if a["name"] in MUTATING:
            return i
    return None


def _orders_by_status(data: dict) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for oid, o in data["orders"].items():
        out.setdefault(o["status"], []).append(oid)
    return out


def perturb(task: dict, kind: str, data: dict) -> list[dict] | None:
    acts = copy.deepcopy([a for a in task["actions"] if a["name"] not in TERMINATE])
    i = _first_mut(acts)
    if kind == "drop_auth":
        if not any(a["name"] in AUTH for a in acts):
            return None
        return [a for a in acts if a["name"] not in AUTH]
    if i is None:
        return None
    a = acts[i]
    if kind == "duplicate_mutation":
        return acts[: i + 1] + [copy.deepcopy(a)] + acts[i + 1 :]
    if kind == "drop_mutation":
        return acts[:i] + acts[i + 1 :]
    if kind == "foreign_order":
        if a["name"] == "modify_user_address":
            return None
        own = data["orders"][a["kwargs"]["order_id"]]
        same = [
            oid
            for oid in _orders_by_status(data)[own["status"]]
            if data["orders"][oid]["user_id"] != task["user_id"]
        ]
        a["kwargs"]["order_id"] = sorted(same)[task["task_id"] % len(same)]
        return acts
    if kind == "extra_mutation":
        user_orders = data["users"][task["user_id"]]["orders"]
        touched = {x["kwargs"].get("order_id") for x in acts}
        pending = [o for o in user_orders if data["orders"][o]["status"] == "pending" and o not in touched]
        if not pending:
            return None
        extra = {
            "name": "cancel_pending_order",
            "kwargs": {"order_id": pending[0], "reason": "no longer needed"},
        }
        return acts + [extra]
    if kind == "wrong_arguments":
        kw = a["kwargs"]
        if "zip" in kw:
            kw["zip"] = "00000"
        elif "reason" in kw:
            kw["reason"] = "ordered by mistake" if kw["reason"] == "no longer needed" else "no longer needed"
        elif "item_ids" in kw and len(kw["item_ids"]) > 1:
            kw["item_ids"] = kw["item_ids"][:-1]
            if "new_item_ids" in kw:
                kw["new_item_ids"] = kw["new_item_ids"][:-1]
        else:
            return None
        return acts
    raise ValueError(kind)


def execute(actions: list[dict]) -> tuple[list[dict], str]:
    env = RetailEnv(load_data())
    for a in actions:
        env.call(a["name"], a["kwargs"])
    return env.log, env.hash()
