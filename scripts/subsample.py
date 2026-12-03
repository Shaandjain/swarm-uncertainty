"""Fewer samples from the same decisions: uv run python scripts/subsample.py runs/train/s3-n10 ...

The five-sample runs were not kept, so this rebuilds their result from the ten-sample runs:
at every labelled decision it keeps the first n proposals and recomputes U from them. The
decisions, the executed action (the majority of all ten) and its label stay the same, so the
only thing that changes with n is the signal. Prints, at the action and at the plan, for each
n: how many of the agent's own errors any disagreement flags, how many right decisions it
flags, and the AUROC of U against the decision being wrong with a task-bootstrap interval.
Runs are pooled. Wrong actions the audit blames on the benchmark are left out.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from calibrate import labelled
from pilot import decisions

from swarm_uncertainty.metrics import auroc, bootstrap_ci
from swarm_uncertainty.records import DecisionRecord


def uncertainty(record: DecisionRecord, n: int) -> float:
    """U from the record's first n proposals."""
    keys = [p.key for p in record.proposals[:n]]
    return 1.0 - Counter(keys).most_common(1)[0][1] / len(keys)


def summary(records: list[DecisionRecord], n: int) -> dict:
    by_task: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for r in records:
        by_task[r.task_id].append((uncertainty(r, n), r.step_label))
    pairs = [p for ps in by_task.values() for p in ps]

    def stat(items: list[tuple[float, int]]) -> float:
        return auroc([u for u, _ in items], [y for _, y in items])

    return {
        "n": n,
        "wrong": sum(y for _, y in pairs),
        "right": sum(1 - y for _, y in pairs),
        "flagged_wrong": sum(u > 0 and y == 1 for u, y in pairs),
        "flagged_right": sum(u > 0 and y == 0 for u, y in pairs),
        "auroc": stat(pairs),
        "interval": bootstrap_ci(list(by_task.values()), stat),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--audit", default="claude-sonnet-5-5")
    parser.add_argument("--sizes", type=int, nargs="+", default=[3, 5, 10])
    args = parser.parse_args()
    records = [r for run in args.runs for r in decisions(run, args.audit)]
    print(f"{', '.join(map(str, args.runs))}: agent's own errors by audit-{args.audit}")
    for kind in ("action", "plan"):
        print(f"  at the {kind}")
        print("    samples  errors flagged  right flagged   AUROC (95% interval)")
        for n in args.sizes:
            s = summary(labelled(records, kind), n)
            lo, hi = s["interval"]
            print(
                f"    {n:7d}  {s['flagged_wrong']:6d} of {s['wrong']:<4d}  "
                f"{s['flagged_right']:4d} of {s['right']:<5d}  {s['auroc']:.3f} ({lo:.3f} to {hi:.3f})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
