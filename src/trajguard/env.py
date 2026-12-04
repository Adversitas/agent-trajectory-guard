"""Retail environment: the tau-bench retail mock database plus its 16 tools.

The state hash follows tau-bench's reward: an episode is correct when the final
database is byte-for-byte equal (after canonical hashing) to the database obtained by
replaying the gold actions.
"""

from __future__ import annotations

import copy
import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any

from trajguard.vendor.tau_retail import ALL_TOOLS

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

TOOLS = {t.get_info()["function"]["name"]: t for t in ALL_TOOLS}
TOOL_SCHEMAS = [t.get_info() for t in ALL_TOOLS]

#: Tools that change the database.
MUTATING = frozenset(
    {
        "cancel_pending_order",
        "exchange_delivered_order_items",
        "modify_pending_order_address",
        "modify_pending_order_items",
        "modify_pending_order_payment",
        "modify_user_address",
        "return_delivered_order_items",
    }
)
#: Tools that end the conversation in tau-bench (not replayed for the gold state).
TERMINATE = frozenset({"transfer_to_human_agents"})
#: Tools that authenticate the user.
AUTH = frozenset({"find_user_id_by_email", "find_user_id_by_name_zip"})


def _to_hashable(item: Any) -> Any:
    if isinstance(item, dict):
        return tuple((k, _to_hashable(v)) for k, v in sorted(item.items()))
    if isinstance(item, list):
        return tuple(_to_hashable(v) for v in item)
    return item


def state_hash(data: dict) -> str:
    """Same canonical hash as tau-bench's ``Env.get_data_hash``."""
    return sha256(str(_to_hashable(data)).encode("utf-8")).hexdigest()


@lru_cache(maxsize=2)
def _load_raw(data_dir: str) -> str:
    d = Path(data_dir) / "raw"
    blob = {
        "orders": json.loads((d / "orders.json").read_text(encoding="utf-8")),
        "products": json.loads((d / "products.json").read_text(encoding="utf-8")),
        "users": json.loads((d / "users.json").read_text(encoding="utf-8")),
    }
    return json.dumps(blob)


def load_data(data_dir: Path | None = None) -> dict:
    """Return a fresh, independent copy of the database."""
    return json.loads(_load_raw(str(data_dir or DATA_DIR)))


class RetailEnv:
    """A database plus a ``call`` method; every call is logged."""

    def __init__(self, data: dict | None = None) -> None:
        self.data = data if data is not None else load_data()
        self.log: list[dict] = []

    def call(self, name: str, kwargs: dict) -> str:
        if name not in TOOLS:
            out = f"Error: unknown tool {name}"
        else:
            try:
                out = TOOLS[name].invoke(data=self.data, **kwargs)
            except Exception as exc:  # bad arguments from an LLM, as in tau-bench
                out = f"Error: {exc}"
        self.log.append({"name": name, "kwargs": kwargs, "output": out})
        return out

    def hash(self) -> str:
        return state_hash(self.data)

    def snapshot(self) -> dict:
        return copy.deepcopy(self.data)


def gold_hash(actions: list[dict], data: dict | None = None) -> str:
    """Hash of the database after replaying the gold actions (tau-bench reward target)."""
    env = RetailEnv(copy.deepcopy(data) if data is not None else None)
    for a in actions:
        if a["name"] not in TERMINATE:
            env.call(a["name"], a["kwargs"])
    return env.hash()
