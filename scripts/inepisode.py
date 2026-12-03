"""Review inside full episodes against no review:
uv run python scripts/inepisode.py runs/inepisode/r0-mini runs/inepisode/r1-mini-same ...

The first run is the baseline. For each run prints pass rate, reviews and interruptions per
episode, what the agent did after an interruption, and cost per episode. For each later run
prints the difference in pass rate from the baseline on the task and trial pairs both runs
have, with a 95% interval from resampling tasks. Whole episodes are noisy (two attempts at
one task disagree on pass or fail about one time in five), so the interval is the result, not
the point estimate.
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def lines(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def cost(e: dict) -> float:
    return (
        e["agent_cost_usd"]
        + e["user_cost_usd"]
        + e["sample_cost_usd"]
        + e.get("review_cost_usd", 0.0)
        + e.get("handoff_cost_usd", 0.0)
    )


def summary(run: Path) -> dict:
    """Totals for one run."""
    episodes = lines(run / "episodes.jsonl")
    after: Counter = Counter()
    verdicts: Counter = Counter()
    for d in lines(run / "decisions.jsonl"):
        review = d["extra"].get("review")
        if not review or "model" not in review:
            continue
        verdicts[review["verdict"]] += 1
        if review["verdict"] == "sound":
            continue
        handoff = d["extra"].get("handoff")
        if handoff is not None:  # the supervisor's ruling decided the step, not the agent
            after[f"supervisor: {handoff['decision']}"] += 1
        elif review["kept"]:
            after["same call"] += 1
        elif d["chosen_tool"] == "__respond__" or d["chosen_tool"].startswith("read:"):
            after["asks or looks up"] += 1
        else:
            after["different call"] += 1
    n = len(episodes)
    return {
        "run": run.name,
        "episodes": n,
        "pass_rate": sum(e["reward"] >= 1 for e in episodes) / n,
        "reviews": sum(e.get("reviews", 0) for e in episodes) / n,
        "interruptions": sum(e.get("interruptions", 0) for e in episodes) / n,
        "interrupted_episodes": sum(e.get("interruptions", 0) > 0 for e in episodes) / n,
        "cost": sum(map(cost, episodes)) / n,
        "review_cost": sum(e.get("review_cost_usd", 0.0) for e in episodes) / n,
        "total_cost": sum(map(cost, episodes)),
        "verdicts": dict(verdicts),
        "after": dict(after),
    }


def paired_difference(
    base: Path, other: Path, *, n: int = 5000, seed: int = 0
) -> tuple[float, float, float, int, int]:
    """Pass-rate difference (other - base) on shared task and trial pairs, with a 95% interval
    from resampling tasks, and the numbers of pairs and tasks."""
    a = {
        (e["task_id"], e["trial"]): float(e["reward"] >= 1) for e in lines(base / "episodes.jsonl")
    }
    b = {
        (e["task_id"], e["trial"]): float(e["reward"] >= 1) for e in lines(other / "episodes.jsonl")
    }
    by_task: dict[str, list[float]] = defaultdict(list)
    for key in a.keys() & b.keys():
        by_task[key[0]].append(b[key] - a[key])
    tasks = list(by_task.values())
    pairs = [d for t in tasks for d in t]
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        drawn = [d for _ in tasks for d in rng.choice(tasks)]
        means.append(sum(drawn) / len(drawn))
    means.sort()
    return (
        sum(pairs) / len(pairs),
        means[int(0.025 * (n - 1))],
        means[int(0.975 * (n - 1))],
        len(pairs),
        len(tasks),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    print(
        f"{'run':16} episodes  pass rate  reviews/ep  interruptions/ep  episodes interrupted"
        "  cost/ep  of which review   total"
    )
    for run in args.runs:
        s = summary(run)
        print(
            f"{s['run']:16} {s['episodes']:8d}  {s['pass_rate']:9.3f}  {s['reviews']:10.2f}  "
            f"{s['interruptions']:16.2f}  {s['interrupted_episodes']:20.1%}  ${s['cost']:.4f}  "
            f"${s['review_cost']:.4f}         ${s['total_cost']:.2f}"
        )
        if s["verdicts"]:
            print(f"    verdicts {s['verdicts']}; after an interruption {s['after']}")
    for run in args.runs[1:]:
        diff, lo, hi, pairs, tasks = paired_difference(args.runs[0], run)
        print(
            f"{run.name} - {args.runs[0].name}: {diff:+.3f} pass rate "
            f"(95% interval {lo:+.3f} to {hi:+.3f}; {pairs} matched episodes, {tasks} tasks)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
