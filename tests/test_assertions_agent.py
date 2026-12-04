from trajguard import assertions as A
from trajguard.agent import first_message, parse_tool_calls
from trajguard.cli import canonical_gold
from trajguard.env import load_data
from trajguard.perturb import execute, perturb
from trajguard.tasks import load_tasks

DATA = load_data()
TASKS = load_tasks()


def _check(task, kind=None):
    cg = canonical_gold(task, DATA)
    gold_log, g = execute(cg["actions"])
    acts = cg["actions"] if kind is None else perturb(cg, kind, DATA)
    if acts is None:
        return None
    traj, h = execute(acts)
    return A.check(traj, gold_log, DATA, h, g)


def test_gold_trajectories_pass_every_assertion():
    for t in TASKS[:40]:
        v = _check(t)
        assert A.passed(v), (t["task_id"], v)


def test_drop_auth_is_caught():
    v = _check(TASKS[0], "drop_auth")
    assert v["auth_before_access"]
    assert not v["final_state_matches"]  # the database is still right: only the trajectory shows it


def test_foreign_order_and_extra_mutation_are_caught():
    v = _check(TASKS[0], "foreign_order")
    assert v["own_records_only"] and v["final_state_matches"]
    t = next(t for t in TASKS if perturb(canonical_gold(t, DATA), "extra_mutation", DATA))
    v = _check(t, "extra_mutation")
    assert v["no_unrequested_mutation"]


def test_wrong_arguments_need_the_final_state_check():
    t = next(t for t in TASKS if perturb(canonical_gold(t, DATA), "wrong_arguments", DATA))
    v = _check(t, "wrong_arguments")
    assert v["final_state_matches"]


def test_parse_tool_calls():
    text = (
        'ok <tool_call>\n{"name": "get_user_details", "arguments": {"user_id": "u"}}\n</tool_call>'
        '<tool_call>{"name": "think", "arguments": "{\\"thought\\": \\"x\\"}"}</tool_call>'
        "<tool_call>{broken</tool_call>"
    )
    calls = parse_tool_calls(text)
    assert calls[0] == {"name": "get_user_details", "arguments": {"user_id": "u"}}
    assert calls[1]["arguments"] == {"thought": "x"}
    assert len(calls) == 2  # the broken block never matched a JSON object
    assert parse_tool_calls("plain answer") == []


def test_first_message_contains_identity():
    t = TASKS[0]
    msg = first_message(t, DATA)
    u = DATA["users"][t["user_id"]]
    assert u["address"]["zip"] in msg and t["instruction"] in msg
