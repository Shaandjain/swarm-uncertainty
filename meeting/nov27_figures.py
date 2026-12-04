"""Figures for the meeting document, drawn from the runs under runs/ (not hard-coded).
Run: uv run --group plots python meeting/nov27_figures.py
Needs the audits (scripts/audit.py), reviews (scripts/review.py) and replays
(scripts/intervene.py) of the train, test, target and weaker-agent runs, and the in-episode
runs under runs/inepisode. Writes meeting/nov27-*.png (first meeting document) and
meeting/dec3-*.png (added December 3) and
meeting/dec4-*.png (added December 4; needs scripts/handoff.py model on the weaker-agent run).
"""

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "scripts"))

from calibrate import labelled
from inepisode import paired_difference, summary
from pilot import decisions
from signals import rows_of, signals
from subsample import summary as subsample_summary

from swarm_uncertainty.calibration import certainty
from swarm_uncertainty.signals import AGENT_KINDS

for font in (HERE / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(font))
plt.rcParams.update(
    {
        "font.family": ["EB Garamond", "serif"],
        "font.size": 15,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 16,
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)
NAVY, LIGHT, GREY, RED = "#1f3a5f", "#a9bcd6", "#8a8a8a", "#a8503a"
ANNOTATOR = "claude-sonnet-5-5"
RUNS = Path("runs")
UNSELECTED = [RUNS / "train/s3-n10", RUNS / "test/s3-n10-test"]
ALL = [*UNSELECTED, RUNS / "target/s3-target", RUNS / "target/s4-target"]
HAIKU = [*UNSELECTED, RUNS / "target/s3-target"]
MINI = RUNS / "mini/s3-n10-mini"
MINI_MODEL = "gpt-4.1-mini-2025-04-14"
EPISODE_ARMS = {
    "r0-mini": "No review",
    "r1-mini-same": "Review by the\nsame model",
    "r1-mini-sonnet": "Review by a\nstronger model",
}


def bucket(c: float) -> str:
    return "all 10 agree" if c >= 1 else "7 to 9 agree" if c >= 0.7 else "6 or fewer agree"


BUCKETS = ("all 10 agree", "7 to 9 agree", "6 or fewer agree")


def certainty_figure() -> None:
    """Share of decisions that are wrong at each level of agreement."""
    records = [r for run in UNSELECTED for r in decisions(run, ANNOTATOR)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, kind in zip(axes, ("action", "plan"), strict=True):
        wrong, total = Counter(), Counter()
        for r in labelled(records, kind):
            total[bucket(certainty(r))] += 1
            wrong[bucket(certainty(r))] += r.step_label
        rates = [wrong[b] / total[b] for b in BUCKETS]
        bars = ax.bar(BUCKETS, rates, color=[NAVY, LIGHT, LIGHT], width=0.6)
        for bar, b in zip(bars, BUCKETS, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{wrong[b]} of {total[b]}",
                ha="center",
            )
        ax.set(title=f"At the {kind}", ylim=(0, 0.45))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[0].set_ylabel("decisions that were wrong")
    fig.supxlabel("how many of the 10 samples chose the same action", fontsize=15)
    fig.tight_layout()
    fig.savefig(HERE / "nov27-1-certainty.png")


def sources_figure() -> None:
    """Wrong actions by where the error came from."""
    groups = {
        "slip": "Agent: right product,\nwrong item ID",
        "interpretation": "Agent: misread the\nrequest or policy",
        "policy": "Agent: misread the\nrequest or policy",
    }
    other = "Not the agent:\nbenchmark error"
    counts: Counter = Counter()
    for run in ALL:
        with (run / f"audit-{ANNOTATOR}.jsonl").open() as handle:
            for a in map(json.loads, handle):
                counts[groups.get(a["category"], other)] += 1
    names = [*dict.fromkeys(groups.values()), other]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.bar(names, [counts[n] for n in names], color=[NAVY, NAVY, GREY], width=0.6)
    ax.bar_label(bars, padding=3)
    ax.set(
        ylabel="wrong actions",
        title=f"Where the {sum(counts.values())} wrong actions came from",
        ylim=(0, max(counts.values()) * 1.15),
    )
    fig.savefig(HERE / "nov27-2-sources.png")


def signals_figure() -> None:
    """How many of the agent's own errors each signal catches, and its false alarms."""
    rows = [r for run in UNSELECTED for r in rows_of(run, ANNOTATOR)]
    rows = [r for r in rows if len(r["reviews"]) == 2]
    kinds = [r["kind"] for r in rows]
    shown = {
        "action split": "Action samples disagree",
        "plan split": "Plan samples disagree",
        "plan != call": "Call differs from plan samples",
        "review wrong (haiku-5-5)": "Review by the same model",
        "review wrong (sonnet-5-5)": "Review by a stronger model",
    }
    errors = sum(k in AGENT_KINDS for k in kinds)
    right = kinds.count("right")
    flags = signals(rows)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, (name, label) in enumerate(shown.items()):
        caught = sum(f and k in AGENT_KINDS for f, k in zip(flags[name], kinds, strict=True))
        alarms = sum(f and k == "right" for f, k in zip(flags[name], kinds, strict=True))
        ax.barh(i, caught, color=RED if name.startswith("review") else NAVY, height=0.6)
        ax.text(caught + 0.12, i, f"{caught} of {errors}", va="center")
        ax.text(errors + 1.6, i, f"{alarms / right:.1%}", va="center", ha="right", color=GREY)
    ax.text(errors + 1.6, -0.75, "right actions\nflagged", ha="right", color=GREY, fontsize=13)
    ax.set_yticks(range(len(shown)), list(shown.values()))
    ax.invert_yaxis()
    ax.set(
        xlim=(0, errors + 1.7),
        xticks=range(0, errors + 1, 2),
        xlabel="agent's own errors caught",
    )
    ax.set_title(f"Errors each signal catches ({errors} errors in {len(rows)} actions)", loc="left")
    fig.savefig(HERE / "nov27-3-signals.png")


def replay_figure() -> None:
    """Share of fresh samples that make the right call at the wrong-ID states."""
    arms = {
        "control": "Nothing added",
        "verify": "Told to check\nthe call",
        "feedback-claude-haiku-5-5": "Shown the\nreviewer's concern",
    }
    shares, states = [], 0
    for arm in arms:
        gold = n = 0
        for run in UNSELECTED:
            with (run / f"intervene-{arm}.jsonl").open() as handle:
                for row in map(json.loads, handle):
                    if row["kind"] == "slip":
                        n += 1
                        gold += row["after"].count("gold") / len(row["after"])
        shares.append(gold / n)
        states = n
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(list(arms.values()), shares, color=[GREY, LIGHT, NAVY], width=0.6)
    ax.bar_label(bars, labels=[f"{v:.0%}" for v in shares], padding=3)
    ax.set(
        ylim=(0, 1),
        ylabel="samples that make the right call",
        title=f"Fixing a wrong item ID ({states} cases, 10 samples each)",
    )
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    fig.savefig(HERE / "nov27-4-replay.png")


def kinds_figure() -> None:
    """Share of each kind of error each signal flags, for both agents, and the false alarms."""
    panels = [
        ("Haiku 5.5:\nwrong item ID", HAIKU, "slip", "claude-haiku-5-5"),
        ("Haiku 5.5:\nmisread request or policy", HAIKU, "misreading", "claude-haiku-5-5"),
        ("gpt-4.1-mini:\nmisread request or policy", [MINI], "misreading", MINI_MODEL),
        ("Haiku 5.5:\nright actions", HAIKU, "right", "claude-haiku-5-5"),
        ("gpt-4.1-mini:\nright actions", [MINI], "right", MINI_MODEL),
    ]
    labels = ["Samples\ndisagree", "Review,\nsame model", "Review,\nstronger model"]
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.6), sharey=True)
    for ax, (title, runs, kind, same) in zip(axes, panels, strict=True):
        rows = [r for run in runs for r in rows_of(run, ANNOTATOR)]
        rows = [r for r in rows if r["kind"] == kind and {same, ANNOTATOR} <= set(r["reviews"])]
        hits = [
            sum(r["action_certainty"] < 1 for r in rows),
            sum(r["reviews"][same]["review"] != "sound" for r in rows),
            sum(r["reviews"][ANNOTATOR]["review"] != "sound" for r in rows),
        ]
        bars = ax.bar(labels, [h / len(rows) for h in hits], color=[LIGHT, NAVY, RED], width=0.65)
        ax.bar_label(bars, labels=[f"{h} of {len(rows)}" for h in hits], padding=3, fontsize=13)
        ax.set_title(title, fontsize=14)
        ax.set_ylim(0, 1.12)
        ax.tick_params(axis="x", labelsize=11)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[0].set_ylabel("share flagged")
    fig.suptitle(
        "What each signal flags, by kind of error (first three) and on right actions (last two)",
        fontweight="bold",
        fontsize=16,
    )
    fig.tight_layout()
    fig.savefig(HERE / "dec3-1-kinds.png")


def replay_rows(run: Path, arm: str, kind: str) -> list[dict]:
    with (run / f"intervene-{arm}.jsonl").open() as handle:
        return [row for row in map(json.loads, handle) if row["kind"] == kind]


def replays_figure() -> None:
    """Fixed-state replays for each agent's main kind of error: right call, pause, wrong call."""
    panels = [
        (
            "Haiku 5.5, wrong item ID",
            HAIKU,
            "slip",
            {
                "control": "Nothing\nadded",
                "verify": "Told to\ncheck",
                "feedback-claude-haiku-5-5": "Concern from\nthe same model",
            },
        ),
        (
            "gpt-4.1-mini, misread request or policy",
            [MINI],
            "misreading",
            {
                "control": "Nothing\nadded",
                "verify": "Told to\ncheck",
                f"feedback-{MINI_MODEL}": "Concern from\nthe same model",
                f"feedback-{ANNOTATOR}": "Concern from a\nstronger model",
            },
        ),
    ]
    parts = {"gold": ("right call", NAVY), "holds": ("asks or looks up", LIGHT)}
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True, width_ratios=[3, 4])
    for ax, (title, runs, kind, arms) in zip(axes, panels, strict=True):
        names = []
        for i, (arm, label) in enumerate(arms.items()):
            rows = [row for run in runs for row in replay_rows(run, arm, kind)]
            bottom = 0.0
            for outcome, (name, color) in parts.items():
                share = sum(r["after"].count(outcome) / len(r["after"]) for r in rows) / len(rows)
                ax.bar(
                    i, share, bottom=bottom, color=color, width=0.6, label=name if i == 0 else None
                )
                if share >= 0.08:
                    ax.text(
                        i,
                        bottom + share / 2,
                        f"{share:.0%}",
                        ha="center",
                        va="center",
                        color="white" if color == NAVY else "black",
                    )
                bottom += share
            names.append(f"{label}\n({len(rows)} cases)")
        ax.set_xticks(range(len(arms)), names, fontsize=12)
        ax.set_title(title, fontsize=15)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[0].set_ylabel("share of 10 fresh samples per case")
    axes[0].legend(loc="upper left")
    fig.suptitle(
        "The agent's next step at its own errors, replayed", fontweight="bold", fontsize=16
    )
    fig.tight_layout()
    fig.savefig(HERE / "dec3-2-replays.png")


def handoff_figure() -> None:
    """The weaker agent's flagged misreadings: who takes the next step, and what they do."""
    arms = [
        ("Nothing added,\nagent decides", replay_rows(MINI, "control", "misreading"), "after"),
        (
            "Concern returned,\nagent decides",
            replay_rows(MINI, f"feedback-{ANNOTATOR}", "misreading"),
            "after",
        ),
    ]
    with (MINI / f"handoff-{ANNOTATOR}.jsonl").open(encoding="utf-8") as handle:
        handed = [r for r in map(json.loads, handle) if r["kind"] == "misreading"]
    arms.append(("Handed over, stronger\nmodel decides", handed, "steps"))
    parts = {
        "gold": ("right call", NAVY),
        "holds": ("asks or looks up", LIGHT),
        "same wrong": ("the flagged wrong call", RED),
    }
    fig, ax = plt.subplots(figsize=(9, 4.8))
    names = []
    for i, (label, rows, field) in enumerate(arms):
        bottom = 0.0
        for outcome, (name, color) in parts.items():
            share = sum(r[field].count(outcome) / len(r[field]) for r in rows) / len(rows)
            ax.bar(i, share, bottom=bottom, color=color, width=0.6, label=name if i == 0 else None)
            if share >= 0.08:
                ax.text(
                    i,
                    bottom + share / 2,
                    f"{share:.0%}",
                    ha="center",
                    va="center",
                    color="black" if color == LIGHT else "white",
                )
            bottom += share
        names.append(f"{label}\n({len(rows)} cases)")
    ax.set_xticks(range(len(arms)), names, fontsize=12)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_ylabel("share of next steps per case")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("gpt-4.1-mini's misreadings: the next step, by who decides")
    fig.tight_layout()
    fig.savefig(HERE / "dec4-1-handoff.png")


def samples_figure() -> None:
    """Errors and right actions flagged by any disagreement among the first 3, 5 or 10 samples."""
    sizes = (3, 5, 10)
    panels = [("Haiku 5.5 (training and held-out tasks)", UNSELECTED), ("gpt-4.1-mini", [MINI])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, (title, runs) in zip(axes, panels, strict=True):
        records = labelled([r for run in runs for r in decisions(run, ANNOTATOR)], "action")
        stats = [subsample_summary(records, n) for n in sizes]
        for offset, key, total, color, name in (
            (-0.2, "flagged_wrong", "wrong", NAVY, "agent's own errors"),
            (0.2, "flagged_right", "right", GREY, "right actions"),
        ):
            bars = ax.bar(
                [i + offset for i in range(len(sizes))],
                [s[key] / s[total] for s in stats],
                width=0.38,
                color=color,
                label=name,
            )
            ax.bar_label(
                bars, labels=[f"{s[key]} of {s[total]}" for s in stats], padding=3, fontsize=12
            )
        ax.set_xticks(range(len(sizes)), [f"first {n}" for n in sizes])
        ax.set_title(title, fontsize=15)
        ax.set_ylim(0, 0.6)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[0].set_ylabel("flagged by any disagreement")
    axes[0].legend(loc="upper left")
    fig.supxlabel("samples of the action used", fontsize=15)
    fig.tight_layout()
    fig.savefig(HERE / "dec3-3-samples.png")


def episodes_figure() -> None:
    """Pass rate and interruptions with the review inside full episodes (weaker agent)."""
    runs = [RUNS / "inepisode" / name for name in EPISODE_ARMS]
    stats = [summary(run) for run in runs]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    bars = ax.bar(
        list(EPISODE_ARMS.values()),
        [s["pass_rate"] for s in stats],
        color=[GREY, NAVY, RED],
        width=0.6,
    )
    ax.bar_label(
        bars, labels=[f"{s['pass_rate']:.3f}\n({s['episodes']} episodes)" for s in stats], padding=3
    )
    ax.set(ylim=(0, 1), ylabel="pass rate", title="Pass rate")
    ax = axes[1]
    names, diffs, lows, highs = [], [], [], []
    for run, label in list(zip(runs, EPISODE_ARMS.values(), strict=True))[1:]:
        diff, lo, hi, pairs, _ = paired_difference(runs[0], run)
        names.append(f"{label}\n({pairs} matched episodes)")
        diffs.append(diff)
        lows.append(diff - lo)
        highs.append(hi - diff)
    ax.bar(names, diffs, color=[NAVY, RED], width=0.5)
    ax.errorbar(names, diffs, yerr=[lows, highs], fmt="none", color="black", capsize=6)
    for i, d in enumerate(diffs):
        ax.text(i + 0.3, d, f"{d:+.3f}", va="center")
    ax.axhline(0, color="black", lw=1)
    ax.set(ylabel="change in pass rate", title="Change from no review (95% interval)")
    ax.tick_params(axis="x", labelsize=12)
    fig.suptitle("gpt-4.1-mini with the review inside the episode", fontweight="bold", fontsize=16)
    fig.tight_layout()
    fig.savefig(HERE / "dec3-4-episodes.png")


def box(ax, x, y, w, h, text, *, fill="white", dashed=False, bold=False):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            fc=fill,
            ec=NAVY,
            lw=1.3,
            ls="--" if dashed else "-",
        )
    )
    ax.text(x, y, text, ha="center", va="center", fontsize=13, fontweight="bold" if bold else None)


def arrow(ax, start, end, label="", *, offset=(0, 0.14), curve=0.0, dashed=False):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": "-|>",
            "color": NAVY,
            "lw": 1.3,
            "ls": "--" if dashed else "-",
            "connectionstyle": f"arc3,rad={curve}",
        },
    )
    if label:
        mx, my = (start[0] + end[0]) / 2 + offset[0], (start[1] + end[1]) / 2 + offset[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=12, color=GREY)


def architecture_figure() -> None:
    """The first setup (agreement between samples) and the current one (review of the call)."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.6))
    for ax in axes:
        ax.set(xlim=(0, 10), ylim=(0, 3.7))
        ax.axis("off")
    w, h = 1.9, 0.9

    ax = axes[0]
    ax.set_title("First setup: agreement between samples", loc="left")
    box(ax, 1.1, 2.4, w, h, "Customer")
    box(ax, 3.6, 2.4, w, h, "Agent", fill=LIGHT)
    box(ax, 6.1, 2.4, w, h, "Sample the\ndecision 10 times")
    box(ax, 8.6, 2.4, w, h, "Uncertainty U\nfrom agreement")
    box(ax, 8.6, 0.6, w, h, "Act on the\nmajority")
    box(ax, 6.1, 0.6, w, h, "Ask the customer\none question")
    arrow(ax, (2.05, 2.5), (2.65, 2.5))
    arrow(ax, (2.65, 2.3), (2.05, 2.3))
    arrow(ax, (4.55, 2.4), (5.15, 2.4))
    arrow(ax, (7.05, 2.4), (7.65, 2.4))
    arrow(ax, (8.6, 1.95), (8.6, 1.05))
    ax.text(8.75, 1.5, r"$U < \tau$", va="center", fontsize=14)
    arrow(ax, (8.0, 1.95), (6.7, 1.05))
    ax.text(7.1, 1.6, r"$U \geq \tau$", va="center", ha="right", fontsize=14)
    ax.plot([5.15, 1.1], [0.6, 0.6], color=NAVY, lw=1.3)
    arrow(ax, (1.1, 0.6), (1.1, 1.95))

    ax = axes[1]
    ax.set_title("Current setup: review of the call", loc="left")
    box(ax, 1.1, 2.2, w, h, "Customer")
    box(ax, 3.6, 2.2, w, h, "Agent", fill=LIGHT)
    box(ax, 6.1, 2.2, w, h, "Proposed call")
    box(ax, 8.6, 2.2, w, h, "Reviewer\n(policy, conversation,\ncall)", fill=LIGHT)
    box(ax, 8.6, 0.6, w, h, "Act")
    box(ax, 3.6, 0.6, w, h, "Human", dashed=True)
    arrow(ax, (2.05, 2.3), (2.65, 2.3))
    arrow(ax, (2.65, 2.1), (2.05, 2.1))
    arrow(ax, (4.55, 2.2), (5.15, 2.2))
    arrow(ax, (7.05, 2.2), (7.65, 2.2))
    arrow(ax, (8.6, 1.75), (8.6, 1.05))
    ax.text(8.75, 1.4, "sound", va="center", fontsize=13, color=GREY)
    arrow(ax, (8.2, 2.68), (4.0, 2.68), curve=0.25)
    ax.text(
        6.1, 3.45, "wrong: the concern goes back to the agent", ha="center", fontsize=13, color=GREY
    )
    arrow(ax, (3.6, 1.75), (3.6, 1.05), dashed=True)
    ax.text(3.75, 1.4, "still disagree (planned)", va="center", fontsize=13, color=GREY)
    fig.tight_layout()
    fig.savefig(HERE / "nov27-0-architecture.png")


def equations() -> None:
    """The uncertainty measure, the threshold fit and the intervention rule, as images."""
    lines = {
        "uncertainty": r"$U(s) \;=\; 1 \;-\; \frac{1}{N}\,\max_{a}\; n_a(s), \qquad N = 10$",
        "threshold": (
            r"$\tau^{*} \;=\; \arg\max_{\tau}\; \mathrm{caught}(\tau)"
            r"\quad \mathrm{subject\ to} \quad "
            r"\frac{\mathrm{calls}(\tau)}{\mathrm{episodes}} \;\leq\; B$"
        ),
        "rule": (
            r"$\mathrm{intervene\ when} \quad "
            r"P(\mathrm{error} \mid \mathrm{flag}) \,\cdot\, q \;>\; c$"
        ),
    }
    with plt.rc_context({"mathtext.fontset": "stix"}):
        for name, text in lines.items():
            fig = plt.figure(figsize=(6, 0.7))
            fig.text(0.5, 0.5, text, ha="center", va="center", fontsize=19)
            fig.savefig(HERE / f"nov27-eq-{name}.png", pad_inches=0.05)
            plt.close(fig)


if __name__ == "__main__":
    architecture_figure()
    equations()
    certainty_figure()
    sources_figure()
    signals_figure()
    replay_figure()
    kinds_figure()
    replays_figure()
    samples_figure()
    if (MINI / f"handoff-{ANNOTATOR}.jsonl").exists():
        handoff_figure()
    if all((RUNS / "inepisode" / name / "episodes.jsonl").exists() for name in EPISODE_ARMS):
        episodes_figure()
