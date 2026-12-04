from pathlib import Path

from trajguard.env import MUTATING, TOOLS, RetailEnv, gold_hash, load_data, state_hash
from trajguard.tasks import load_tasks, parse_tau_tasks


def test_tools_and_mutating_set():
    assert len(TOOLS) == 16
    assert MUTATING <= set(TOOLS)
    assert len(MUTATING) == 7


def test_load_data_is_independent_copy():
    a, b = load_data(), load_data()
    oid = next(iter(a["orders"]))
    a["orders"][oid]["status"] = "changed"
    assert b["orders"][oid]["status"] != "changed"


def test_state_hash_tracks_changes():
    env = RetailEnv()
    h0 = env.hash()
    pending = next(o for o, v in env.data["orders"].items() if v["status"] == "pending")
    out = env.call("cancel_pending_order", {"order_id": pending, "reason": "no longer needed"})
    assert not out.startswith("Error")
    assert env.hash() != h0
    # the state machine rejects a second cancellation of the same order
    assert env.call("cancel_pending_order", {"order_id": pending, "reason": "no longer needed"}).startswith(
        "Error"
    )


def test_unknown_tool_and_bad_arguments_become_errors():
    env = RetailEnv()
    assert env.call("delete_everything", {}).startswith("Error: unknown tool")
    assert env.call("get_order_details", {"wrong": 1}).startswith("Error")
    assert len(env.log) == 2


def test_tasks_loaded_and_gold_changes_state():
    tasks = load_tasks()
    assert len(tasks) == 115
    t = tasks[0]
    assert t["task_id"] == 0 and t["actions"]
    assert gold_hash(t["actions"]) != state_hash(load_data())


def test_parse_tau_tasks(tmp_path: Path):
    src = tmp_path / "tasks.py"
    src.write_text(
        "TASKS = [Task(annotator='0', user_id='u1', instruction='hi', "
        "actions=[Action(name='get_user_details', kwargs={'user_id': 'u1'})], outputs=['x'])]",
        encoding="utf-8",
    )
    tasks = parse_tau_tasks(src)
    assert tasks == [
        {
            "user_id": "u1",
            "instruction": "hi",
            "actions": [{"name": "get_user_details", "kwargs": {"user_id": "u1"}}],
            "outputs": ["x"],
            "task_id": 0,
        }
    ]
