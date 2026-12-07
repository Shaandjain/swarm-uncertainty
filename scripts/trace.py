"""Why review inside the episode does or does not turn into passed tasks:
uv run python scripts/trace.py runs/inepisode/r0-mini runs/inepisode/r1-mini-same ...

The first run is the no-review baseline. For each review run this follows every interruption
(a review that did not answer sound) through the stored episode and prints:

  1. where the baseline's failures come from: episodes that fail with a wrong call, and
     episodes that fail without one (nothing a review of calls can catch);
  2. what the reviewer was shown: its verdicts on calls that match the answer key, calls
     that do not, and calls made after the episode had already left the answer key;
  3. for each of those, what the agent did next (same call, another call, a pause) and what
     it finally executed once any pause was over;
  4. the episode outcomes behind each path, beside the baseline pass rate on the same tasks.

A call is "right" when it matches an answer-key action not yet used, as in labels.py, so about
a quarter of the calls counted wrong here are benchmark errors (the audit of the ten-sample
run found 10 of 41). No model is called.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from swarm_uncertainty.actions import READ_PREFIX, RESPOND_TOOL, TRANSFER_TOOLS, action_key
from swarm_uncertainty.tasks import gold_actions, load_tasks


def lines(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def holds(tool: str) -> bool:
    return tool == RESPOND_TOOL or tool.startswith(READ_PREFIX)


def episodes_of(run: Path) -> dict[tuple[str, int], dict]:
    """Each episode with its decisions in order and each decision's reviewed and sent call
    judged against the answer-key actions still unused at that point."""
    cfg = json.loads((run / "config.json").read_text())
    tasks = {t["id"]: t for t in load_tasks(cfg["domain"], cfg["split"])}
    by_episode: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for d in lines(run / "decisions.jsonl"):
        if d["decision_type"] != "plan":
            by_episode[(d["task_id"], d["trial"])].append(d)
    out = {}
    for e in lines(run / "episodes.jsonl"):
        key = (e["task_id"], e["trial"])
        remaining = Counter(
            action_key(a["name"], a.get("arguments")) for a in gold_actions(tasks[e["task_id"]])
        )
        steps, diverged = [], False
        for d in sorted(by_episode.get(key, []), key=lambda d: d["decision_index"]):
            review = d["extra"].get("review") or {}
            sent = action_key(d["chosen_tool"], d["chosen_args"])
            reviewed = (
                action_key(review["reviewed_tool"], review["reviewed_args"])
                if "reviewed_tool" in review
                else sent
            )
            step = {
                "verdict": review.get("verdict"),
                "reviewed_key": reviewed,
                "reviewed_right": remaining[reviewed] > 0,
                "sent_key": sent,
                "sent_holds": holds(d["chosen_tool"]),
                "sent_right": remaining[sent] > 0,
                "sent_transfer": d["chosen_tool"] in TRANSFER_TOOLS,
                "after_divergence": diverged,
            }
            if not step["sent_holds"]:
                if step["sent_right"]:
                    remaining[sent] -= 1
                else:
                    diverged = True
            steps.append(step)
        out[key] = {
            "passed": e["reward"] >= 1,
            "steps": steps,
            "wrong_call": diverged,
            "missing": sum(
                n
                for k, n in remaining.items()
                if n > 0 and not k.startswith("transfer_to_human_agents")
            ),
        }
    return out


def share(n: int, total: int) -> str:
    return f"{n:4d} of {total:<4d} ({n / total:4.0%})" if total else "   0 of 0"


def failures(title: str, episodes: dict) -> None:
    eps = list(episodes.values())
    failed = [e for e in eps if not e["passed"]]
    wrong = [e for e in failed if e["wrong_call"]]
    print(f"{title}: {len(eps)} episodes, {len(failed)} failed")
    print(f"  failed after a call that is not in the answer key   {share(len(wrong), len(failed))}")
    print(
        "  failed with every call in the answer key            "
        f"{share(len(failed) - len(wrong), len(failed))}"
    )
    passed_wrong = sum(e["passed"] and e["wrong_call"] for e in eps)
    print(f"  passed despite a call not in the answer key         {passed_wrong}")


def kind(step: dict) -> str:
    if step["after_divergence"]:
        return "after an earlier wrong call"
    return "right call" if step["reviewed_right"] else "wrong call"


KINDS = ("right call", "wrong call", "after an earlier wrong call")


def final_action(steps: list[dict], at: int) -> str:
    """What the agent executed once the interruption at steps[at] had played out."""
    step = steps[at]
    for later in [step, *steps[at + 1 :]]:
        if later["sent_holds"]:
            continue
        if later["sent_key"] == step["reviewed_key"]:
            return "the reviewed call"
        if later["sent_transfer"]:
            return "a transfer to a human"
        return "another call, right" if later["sent_right"] else "another call, wrong"
    return "no call at all"


def trace(title: str, episodes: dict, baseline: dict) -> None:
    base_rate: dict[str, list[bool]] = defaultdict(list)
    trials = {trial for _, trial in episodes}
    for (task, trial), e in baseline.items():
        if trial in trials:
            base_rate[task].append(e["passed"])

    def expected(keys: list[tuple[str, int]]) -> float:
        rates = [sum(base_rate[t]) / len(base_rate[t]) for t, _ in keys if base_rate[t]]
        return sum(rates) / len(rates) if rates else float("nan")

    print(f"\n{title}")
    reviewed = [
        (key, i, s)
        for key, e in episodes.items()
        for i, s in enumerate(e["steps"])
        if s["verdict"] in ("sound", "unsure", "wrong")
    ]
    print("  what the reviewer was shown, and how often it objected")
    for k in KINDS:
        rows = [s for _, _, s in reviewed if kind(s) == k]
        flagged = sum(s["verdict"] != "sound" for s in rows)
        print(f"    {k:28} {share(flagged, len(rows))} flagged")

    flagged_rows = [(key, i, s) for key, i, s in reviewed if s["verdict"] != "sound"]
    print("  after an interruption: the agent's next step, then what it finally executed")
    for k in KINDS:
        rows = [(key, i, s) for key, i, s in flagged_rows if kind(s) == k]
        if not rows:
            continue
        nxt: Counter = Counter()
        final: Counter = Counter()
        outcome: dict[str, list[bool]] = defaultdict(list)
        for key, i, s in rows:
            nxt[
                "pauses"
                if s["sent_holds"]
                else "same call"
                if s["sent_key"] == s["reviewed_key"]
                else "another call"
            ] += 1
            f = final_action(episodes[key]["steps"], i)
            final[f] += 1
            outcome[f].append(episodes[key]["passed"])
        keys = [key for key, _, _ in rows]
        passed = sum(episodes[key]["passed"] for key in keys)
        print(
            f"    {k}: {len(rows)} interruptions; next step "
            + ", ".join(f"{n} {name}" for name, n in nxt.most_common())
        )
        for name, n in final.most_common():
            print(
                f"      finally executed {name:22} {n:3d}   "
                f"episode passed {sum(outcome[name]):3d} of {n}"
            )
        print(
            f"      episodes passed {passed} of {len(rows)} ({passed / len(rows):.0%}); "
            f"the same tasks pass {expected(keys):.0%} without review"
        )

    groups = {
        "never interrupted": [],
        "interrupted only on right calls": [],
        "interrupted on a wrong call": [],
        "interrupted only after an earlier wrong call": [],
    }
    for key, e in episodes.items():
        kinds = {kind(s) for s in e["steps"] if s["verdict"] in ("unsure", "wrong")}
        if not kinds:
            groups["never interrupted"].append(key)
        elif "wrong call" in kinds:
            groups["interrupted on a wrong call"].append(key)
        elif "right call" in kinds:
            groups["interrupted only on right calls"].append(key)
        else:
            groups["interrupted only after an earlier wrong call"].append(key)
    print("  episodes by what was interrupted: pass rate, and the same tasks without review")
    total = 0.0
    for name, keys in groups.items():
        if not keys:
            continue
        rate = sum(episodes[k]["passed"] for k in keys) / len(keys)
        base = expected(keys)
        total += (rate - base) * len(keys) / len(episodes)
        print(
            f"    {name:45} {len(keys):3d} episodes  {rate:.3f} against {base:.3f}  "
            f"contributes {(rate - base) * len(keys) / len(episodes):+.3f}"
        )
    print(f"    sum of contributions {total:+.3f}")
    missed = [
        key
        for key, e in episodes.items()
        if any(
            s["verdict"] == "sound" and not s["after_divergence"] and not s["reviewed_right"]
            for s in e["steps"]
        )
    ]
    print(
        f"  wrong calls the reviewer called sound: {len(missed)} episodes, "
        f"{sum(episodes[k]['passed'] for k in missed)} passed"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    baseline = episodes_of(args.runs[0])
    failures(args.runs[0].name, baseline)
    for run in args.runs[1:]:
        episodes = episodes_of(run)
        print()
        failures(run.name, episodes)
        trace(run.name, episodes, baseline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
