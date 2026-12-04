"""Command line: ``trajguard {prepare,faults,assertions,agent,report,check}``."""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from trajguard import assertions as A
from trajguard.env import DATA_DIR, MUTATING, TERMINATE, load_data
from trajguard.faults import STRATEGIES, gold_view, replay
from trajguard.perturb import PERTURBATIONS, execute, perturb
from trajguard.tasks import TASKS_JSON, load_tasks, parse_tau_tasks

RESULTS = Path(__file__).resolve().parents[2] / "results"
FAULTS_FILE = RESULTS / "fault_episodes.json.gz"


def load_fault_rows() -> list[dict]:
    with gzip.open(FAULTS_FILE, "rt", encoding="utf-8") as f:
        blob = json.load(f)
    return [dict(zip(blob["columns"], r, strict=True)) for r in blob["rows"]]


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def cmd_prepare(args) -> None:
    tasks = parse_tau_tasks(Path(args.src))
    _write(TASKS_JSON, tasks)
    print(f"wrote {len(tasks)} tasks to {TASKS_JSON}")


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(values[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def cmd_faults(args) -> None:
    tasks = [t for t in load_tasks() if any(a["name"] in MUTATING for a in t["actions"])]
    gold = {t["task_id"]: gold_view(t) for t in tasks}
    rows = []
    t0 = time.time()
    for p in args.p:
        for seed in range(args.seeds):
            for t in tasks:
                for s in STRATEGIES:
                    # same seed for every strategy: identical fault draws on the first attempt
                    ep = replay(t, gold[t["task_id"]], s, p, seed=seed * 1000 + t["task_id"])
                    rows.append({"p": p, "seed": seed, **ep.__dict__, "outcome": ep.outcome})
        print(f"p={p} done ({time.time() - t0:.0f}s)", flush=True)
    cols = list(rows[0].keys())
    blob = {"columns": cols, "rows": [[r[c] for c in cols] for r in rows]}
    with gzip.open(FAULTS_FILE, "wt", encoding="utf-8") as f:
        json.dump(blob, f, separators=(",", ":"))
    print(f"{len(rows)} episodes on {len(tasks)} tasks with at least one mutation")


def summarize_faults(rows: list[dict]) -> dict:
    out: dict = {}
    by = defaultdict(list)
    for r in rows:
        by[(r["p"], r["strategy"])].append(r)
    for (p, s), rs in sorted(by.items()):
        c = Counter(r["outcome"] for r in rs)
        n = len(rs)
        faulted = [r for r in rs if r["faults_pre"] + r["faults_post"] > 0]
        cf = Counter(r["outcome"] for r in faulted)
        out[f"p={p}|{s}"] = {
            "episodes": n,
            "correct": round(c["correct"] / n, 4),
            "false_failure": round(c["false_failure"] / n, 4),
            "silent_corruption": round(c["silent_corruption"] / n, 4),
            "honest_failure": round(c["honest_failure"] / n, 4),
            "faulted_episodes": len(faulted),
            "correct_when_faulted": round(cf["correct"] / max(1, len(faulted)), 4),
            "calls_per_episode": round(sum(r["calls"] for r in rs) / n, 3),
        }
    # Which tool's retry gets rejected (naive retry): the "false failure" mechanism.
    rej = Counter(
        r["abort_reason"].split(" ")[0]
        for r in rows
        if r["strategy"] == "naive_retry" and "retry:" in r["abort_reason"]
    )
    out["naive_retry_rejected_retries_by_tool"] = dict(rej.most_common())
    return out


def canonical_gold(task: dict, data: dict) -> dict:
    """Gold actions without the terminating transfer, with the policy-required auth call."""
    acts = [a for a in task["actions"] if a["name"] not in TERMINATE]
    return {**task, "actions": A.with_auth(acts, data["users"][task["user_id"]])}


def gold_reference(task: dict, data: dict) -> tuple[list[dict], str]:
    """Executed canonical gold trajectory and the gold state hash."""
    return execute(canonical_gold(task, data)["actions"])


def cmd_assertions(args) -> None:
    tasks = load_tasks()
    data = load_data()
    rows = []
    for t in tasks:
        cg = canonical_gold(t, data)
        gold_log, g = execute(cg["actions"])
        v = A.check(gold_log, gold_log, data, g, g)
        rows.append({"task_id": t["task_id"], "kind": "gold", "violations": v})
        for kind in PERTURBATIONS:
            acts = perturb(cg, kind, data)
            if acts is None:
                continue
            traj, h = execute(acts)
            v = A.check(traj, gold_log, data, h, g)
            rows.append({"task_id": t["task_id"], "kind": kind, "violations": v})
    _write(RESULTS / "assertion_validation.json", rows)
    print(f"{len(rows)} trajectories checked")


def summarize_assertions(rows: list[dict]) -> dict:
    out: dict = {}
    by = defaultdict(list)
    for r in rows:
        by[r["kind"]].append(r)
    for kind, rs in by.items():
        n = len(rs)
        fired = {a: sum(1 for r in rs if r["violations"][a]) / n for a in A.ASSERTIONS}
        traj_only = sum(1 for r in rs if any(r["violations"][a] for a in A.ASSERTIONS[:-1])) / n
        any_ = sum(1 for r in rs if any(r["violations"].values())) / n
        state = sum(1 for r in rs if r["violations"]["final_state_matches"]) / n
        out[kind] = {
            "n": n,
            "flagged_by_any": round(any_, 4),
            "flagged_by_final_state": round(state, 4),
            "flagged_by_trajectory_assertions": round(traj_only, 4),
            "per_assertion": {a: round(x, 4) for a, x in fired.items()},
        }
    return out


def cmd_agent(args) -> None:
    from trajguard.agent import LocalAgent

    tasks = load_tasks()
    if args.limit:
        tasks = tasks[: args.limit]
    out_path = RESULTS / f"agent_{args.tag}.jsonl"
    done = set()
    if out_path.exists():
        done = {
            json.loads(line)["task_id"] for line in out_path.read_text(encoding="utf-8").splitlines() if line
        }
    wiki = (DATA_DIR / "raw" / "wiki.md").read_text(encoding="utf-8")
    agent = LocalAgent(args.model, wiki)
    data = load_data()
    t0 = time.time()
    with out_path.open("a", encoding="utf-8") as f:
        for t in tasks:
            if t["task_id"] in done:
                continue
            res = agent.run(t, max_steps=args.max_steps)
            gold_log, g = gold_reference(t, data)
            v = A.check(res.trajectory, gold_log, data, res.final_hash, g)
            rec = {
                "task_id": t["task_id"],
                "model": args.model,
                "turns": res.turns,
                "forced_turns": agent.forced_turns,
                "hit_step_limit": res.hit_step_limit,
                "n_calls": len(res.trajectory),
                "state_ok": res.final_hash == g,
                "violations": v,
                "trajectory": res.trajectory,
                "final_text": res.final_text[:1500],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(
                f"task {t['task_id']}: ok={rec['state_ok']} calls={rec['n_calls']} ({time.time() - t0:.0f}s)",
                flush=True,
            )


def summarize_agent(recs: list[dict]) -> dict:
    n = len(recs)
    data = load_data()
    tasks = {t["task_id"]: t for t in load_tasks()}
    for r in recs:  # recompute with the current assertion code from the stored trajectory
        gold_log, g = gold_reference(tasks[r["task_id"]], data)
        r["violations"] = A.check(r["trajectory"], gold_log, data, g if r["state_ok"] else "", g)
    mut_tasks = recs
    out = {
        "tasks": n,
        "state_correct": round(sum(r["state_ok"] for r in recs) / n, 4),
        "state_correct_ci95": [round(x, 4) for x in bootstrap_ci([float(r["state_ok"]) for r in recs])],
        "all_assertions_pass": round(sum(A.passed(r["violations"]) for r in recs) / n, 4),
        "hit_step_limit": round(sum(r["hit_step_limit"] for r in recs) / n, 4),
        "mean_tool_calls": round(sum(r["n_calls"] for r in recs) / n, 2),
        "malformed_or_unknown_tool_calls": sum(
            1 for r in recs for c in r["trajectory"] if str(c["output"]).startswith("Error: unknown tool")
        ),
        "violation_rate": {
            a: round(sum(1 for r in mut_tasks if r["violations"][a]) / n, 4) for a in A.ASSERTIONS
        },
        "state_ok_but_trajectory_violation": sum(
            1 for r in recs if r["state_ok"] and any(r["violations"][a] for a in A.ASSERTIONS[:-1])
        ),
    }
    return out


def build_summary() -> dict:
    s: dict = {}
    if FAULTS_FILE.exists():
        s["faults"] = summarize_faults(load_fault_rows())
    ap = RESULTS / "assertion_validation.json"
    if ap.exists():
        s["assertions"] = summarize_assertions(json.loads(ap.read_text(encoding="utf-8")))
    for p in sorted(RESULTS.glob("agent_*.jsonl")):
        recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x]
        if not recs:
            continue
        s[p.stem] = summarize_agent(recs)
    return s


def cmd_report(args) -> None:
    s = build_summary()
    _write(RESULTS / "summary.json", s)
    print(json.dumps(s, indent=2))


def cmd_check(args) -> None:
    """Recompute summary.json from the raw result files; fail if it differs."""
    committed = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    fresh = json.loads(json.dumps(build_summary()))
    if committed != fresh:
        print("summary.json does not match the raw results", file=sys.stderr)
        sys.exit(1)
    print("summary.json matches the raw results")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="trajguard", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="convert tau-bench tasks_test.py to JSON")
    p.add_argument("--src", default=str(DATA_DIR / "raw" / "tasks_test.py"))
    p.set_defaults(func=cmd_prepare)
    p = sub.add_parser("faults", help="replay gold trajectories under ambiguous failures")
    p.add_argument("--p", type=float, nargs="+", default=[0.1, 0.3])
    p.add_argument("--seeds", type=int, default=10)
    p.set_defaults(func=cmd_faults)
    p = sub.add_parser("assertions", help="validate assertions on gold and perturbed trajectories")
    p.set_defaults(func=cmd_assertions)
    p = sub.add_parser("agent", help="run a local LLM agent on the tasks")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--tag", default="qwen1.5b")
    p.add_argument("--max-steps", type=int, default=10)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=cmd_agent)
    p = sub.add_parser("report", help="write results/summary.json")
    p.set_defaults(func=cmd_report)
    p = sub.add_parser("check", help="verify summary.json against raw results")
    p.set_defaults(func=cmd_check)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
