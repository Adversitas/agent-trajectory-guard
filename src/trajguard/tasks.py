"""Load the 115 tau-bench retail test tasks (instruction + gold actions)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from trajguard.env import DATA_DIR

TASKS_JSON = DATA_DIR / "tasks_test.json"


def _literal(node: ast.AST):
    return ast.literal_eval(node)


def parse_tau_tasks(py_path: Path) -> list[dict]:
    """Parse tau-bench's ``tasks_test.py`` without importing tau_bench.

    Each ``Task(...)`` call becomes a dict with user_id, instruction, actions, outputs.
    """
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    tasks: list[dict] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Task"):
            continue
        kw = {k.arg: k.value for k in node.keywords}
        actions = []
        for a in kw["actions"].elts:
            akw = {k.arg: k.value for k in a.keywords}
            actions.append({"name": _literal(akw["name"]), "kwargs": _literal(akw["kwargs"])})
        tasks.append(
            {
                "user_id": _literal(kw["user_id"]),
                "instruction": _literal(kw["instruction"]),
                "actions": actions,
                "outputs": _literal(kw["outputs"]) if "outputs" in kw else [],
            }
        )
    for i, t in enumerate(tasks):
        t["task_id"] = i
    return tasks


def load_tasks(path: Path = TASKS_JSON) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))
