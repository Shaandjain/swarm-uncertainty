"""Build the results workbook: uv run --group plots --with openpyxl python meeting/build_workbook.py

Every number is computed from the runs under runs/ with the same functions as
meeting/nov27_figures.py. Summary tabs come first, in the order of the work, each with its table
and a chart. Data tabs follow, grouped by run in the order the runs were made.
Writes meeting/results-dec4.xlsx.
"""

import json
from collections import Counter
from pathlib import Path

import nov27_figures as F
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.chart.data_source import NumDataSource, NumRef
from openpyxl.chart.error_bar import ErrorBars
from openpyxl.chart.label import DataLabelList
from openpyxl.chart.text import RichText
from openpyxl.drawing.text import CharacterProperties, Paragraph, ParagraphProperties
from openpyxl.drawing.text import Font as DrawingFont
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.properties import PageSetupProperties

HERE = Path(__file__).parent
FACE = "Garamond"
NAVY, LIGHT, GREY, RED = (c.lstrip("#").upper() for c in (F.NAVY, F.LIGHT, F.GREY, F.RED))
BODY = Font(name=FACE, size=12)
BOLD = Font(name=FACE, size=12, bold=True)
TITLE = Font(name=FACE, size=14, bold=True)
NOTE = Font(name=FACE, size=12, italic=True, color="555555")
HEAD_FILL = PatternFill("solid", fgColor=NAVY)
HEAD_FONT = Font(name=FACE, size=12, bold=True, color="FFFFFF")
RULE = Border(bottom=Side(style="thin", color="BBBBBB"))
PCT, NUM3, USD = "0%", "0.000", "$0.0000"

RUN_ORDER = [
    ("R1 train", F.RUNS / "train/s3-n10", "Haiku 5.5, training tasks"),
    ("R2 test", F.RUNS / "test/s3-n10-test", "Haiku 5.5, held-out tasks"),
    ("R3 target-s3", F.RUNS / "target/s3-target", "Haiku 5.5, tasks picked for errors"),
    ("R4 target-s4", F.RUNS / "target/s4-target", "Haiku 5.5, tasks picked for errors (2)"),
    ("R5 mini", F.MINI, "gpt-4.1-mini, weaker agent"),
]
EPISODE_ORDER = [
    ("R6 r0", "r0-mini", "gpt-4.1-mini, no review"),
    ("R7 r1-same", "r1-mini-same", "Review by the same model, concern returned"),
    ("R8 r1-sonnet", "r1-mini-sonnet", "Review by Sonnet 5.5, concern returned"),
    ("R9 r2-handoff", "r2-mini-sonnet-handoff", "Review and handoff to Sonnet 5.5 (partial)"),
]
OUTCOMES = {"gold": "right call", "holds": "asks or looks up", "same wrong": "flagged wrong call"}


def jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def chart_font(size: int = 11, bold: bool = False) -> RichText:
    props = CharacterProperties(latin=DrawingFont(typeface=FACE), sz=size * 100, b=bold)
    return RichText(p=[Paragraph(pPr=ParagraphProperties(defRPr=props), endParaRPr=props)])


class Sheet:
    """One tab: a title, a line saying what it shows, then tables and charts."""

    def __init__(self, wb: Workbook, name: str, title: str, says: str, source: str) -> None:
        self.ws = wb.create_sheet(name[:31])
        self.ws.sheet_view.showGridLines = False
        self.ws.page_setup.orientation = "landscape"
        self.ws.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)
        self.ws.page_setup.fitToHeight = 0
        self.row = 1
        self.widths: dict[int, int] = {}
        for text, font in ((title, TITLE), (says, BODY), (f"Runs: {source}", NOTE)):
            self.ws.cell(self.row, 1, text).font = font
            self.row += 1
        self.row += 1

    def note(self, text: str, font: Font = NOTE) -> None:
        self.ws.cell(self.row, 1, text).font = font
        self.row += 2

    def table(self, header: list[str], rows: list[list], formats: dict[int, str] | None = None):
        """Write a table at the current row. Returns (header row, first data row, last row)."""
        top = self.row
        for c, text in enumerate(header, 1):
            cell = self.ws.cell(top, c, text)
            cell.font, cell.fill = HEAD_FONT, HEAD_FILL
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            self.widths[c] = max(self.widths.get(c, 0), min(len(text), 22))
        for r, values in enumerate(rows, top + 1):
            for c, value in enumerate(values, 1):
                cell = self.ws.cell(r, c, value)
                cell.font, cell.border = BODY, RULE
                if formats and c in formats:
                    cell.number_format = formats[c]
                if not (isinstance(value, str) and value.startswith("=")):
                    self.widths[c] = max(self.widths.get(c, 0), min(len(str(value)), 44))
        last = top + len(rows)
        self.row = last + 2
        return top, top + 1, last

    def bar(
        self,
        title: str,
        span: tuple[int, int, int],
        columns: list[int],
        colors: list[str],
        *,
        y_title: str,
        fmt: str = PCT,
        stacked: bool = False,
        top: float | None = 1.0,
        anchor_col: int | None = None,
        vary: bool = False,
        height: float = 8.5,
        width: float = 17.0,
    ) -> BarChart:
        head, first, last = span
        chart = BarChart()
        chart.type = "col"
        chart.title = title
        chart.title.tx.rich.p[0].pPr = ParagraphProperties(
            defRPr=CharacterProperties(latin=DrawingFont(typeface=FACE), sz=1300, b=True)
        )
        if chart.title.tx.rich.p[0].r:
            chart.title.tx.rich.p[0].r[0].rPr = CharacterProperties(
                latin=DrawingFont(typeface=FACE), sz=1300, b=True
            )
        for column, color in zip(columns, colors, strict=True):
            chart.add_data(
                Reference(self.ws, min_col=column, min_row=head, max_row=last),
                titles_from_data=True,
            )
            chart.series[-1].graphicalProperties.solidFill = color
            chart.series[-1].graphicalProperties.line.solidFill = color
        chart.set_categories(Reference(self.ws, min_col=1, min_row=first, max_row=last))
        if stacked:
            chart.grouping, chart.overlap = "stacked", 100
        chart.gapWidth = 60
        chart.varyColors = vary
        chart.y_axis.title, chart.y_axis.number_format = y_title, fmt
        chart.y_axis.scaling.min = 0 if top is not None else None
        chart.y_axis.scaling.max = top
        chart.y_axis.majorGridlines = None
        chart.x_axis.delete = chart.y_axis.delete = False
        chart.x_axis.txPr = chart.y_axis.txPr = chart_font()
        chart.y_axis.title.tx.rich.p[0].pPr = ParagraphProperties(
            defRPr=CharacterProperties(latin=DrawingFont(typeface=FACE), sz=1100)
        )
        chart.dataLabels = DataLabelList()
        chart.dataLabels.showVal = True
        chart.dataLabels.showSerName = chart.dataLabels.showCatName = False
        chart.dataLabels.showLegendKey = False
        chart.dataLabels.numFmt = fmt
        chart.dataLabels.txPr = chart_font(10)
        if len(columns) == 1:
            chart.legend = None
        else:
            chart.legend.position = "b"
            chart.legend.txPr = chart_font()
        chart.height, chart.width = height, width
        column = anchor_col or max(self.widths) + 2
        self.ws.add_chart(chart, f"{get_column_letter(column)}{head}")
        return chart

    def finish(self) -> None:
        for column, width in self.widths.items():
            self.ws.column_dimensions[get_column_letter(column)].width = max(width + 3, 14)
        self.ws.column_dimensions["A"].width = max(self.widths.get(1, 12) + 3, 30)


def share(numerator: str, denominator: str, row: int) -> str:
    return f"={numerator}{row}/{denominator}{row}"


def flat(label: str) -> str:
    return label.replace("\n", " ")


# ---------- summary tabs, in the order of the work ----------


def certainty_tab(wb: Workbook) -> None:
    s = Sheet(
        wb,
        "1 Certainty",
        "1. Is the agent wrong more often when its samples disagree?",
        "Decisions that were wrong, by how many of the 10 samples chose the same action.",
        "R1 train, R2 test (Haiku 5.5)",
    )
    records = [r for run in F.UNSELECTED for r in F.decisions(run, F.ANNOTATOR)]
    anchor = 7
    for kind in ("action", "plan"):
        wrong, total = Counter(), Counter()
        for r in F.labelled(records, kind):
            total[F.bucket(F.certainty(r))] += 1
            wrong[F.bucket(F.certainty(r))] += r.step_label
        s.note(f"At the {kind}", BOLD)
        s.row -= 1
        start = s.row + 1
        rows = [
            [b, wrong[b], total[b], share("B", "C", start + i)] for i, b in enumerate(F.BUCKETS)
        ]
        span = s.table(["Agreement", "Wrong", "Decisions", "Share wrong"], rows, {4: PCT})
        s.bar(
            f"Wrong decisions at the {kind}",
            span,
            [4],
            [NAVY],
            y_title="decisions that were wrong",
            top=0.5,
            anchor_col=anchor,
            width=12,
        )
        anchor += 8
    s.finish()


def sources_tab(wb: Workbook) -> None:
    s = Sheet(
        wb,
        "2 Error sources",
        "2. Where do the wrong actions come from?",
        "Each wrong action, as classified by the model annotator (not yet hand-checked).",
        "R1 to R4 (Haiku 5.5)",
    )
    groups = {
        "slip": "Agent: right product, wrong item ID",
        "interpretation": "Agent: misread the request or policy",
        "policy": "Agent: misread the request or policy",
    }
    other = "Not the agent: benchmark error"
    names = [*dict.fromkeys(groups.values()), other]
    counts = {code: Counter() for code, _, _ in RUN_ORDER[:4]}
    for code, run, _ in RUN_ORDER[:4]:
        for a in jsonl(run / f"audit-{F.ANNOTATOR}.jsonl"):
            counts[code][groups.get(a["category"], other)] += 1
    codes = list(counts)
    start = s.row + 1
    rows = [
        [n, *(counts[c][n] for c in codes), f"=SUM(B{start + i}:E{start + i})"]
        for i, n in enumerate(names)
    ]
    span = s.table(["Source", *codes, "All runs"], rows)
    s.bar(
        "Where the wrong actions came from",
        span,
        [6],
        [NAVY],
        y_title="wrong actions",
        fmt="0",
        top=None,
        width=14,
    )
    s.finish()


def kinds_tab(wb: Workbook) -> None:
    s = Sheet(
        wb,
        "3 Signals by kind",
        "3. What does each signal flag?",
        "Share of each kind of action that each signal flags. On right actions a flag is a "
        "false alarm.",
        "R1 to R3 (Haiku 5.5), R5 (gpt-4.1-mini)",
    )
    panels = [
        ("Haiku 5.5: wrong item ID", F.HAIKU, "slip", "claude-haiku-5-5"),
        ("Haiku 5.5: misread request or policy", F.HAIKU, "misreading", "claude-haiku-5-5"),
        ("gpt-4.1-mini: misread request or policy", [F.MINI], "misreading", F.MINI_MODEL),
        ("Haiku 5.5: right actions", F.HAIKU, "right", "claude-haiku-5-5"),
        ("gpt-4.1-mini: right actions", [F.MINI], "right", F.MINI_MODEL),
    ]
    start = s.row + 1
    rows = []
    for i, (title, runs, kind, same) in enumerate(panels):
        found = [r for run in runs for r in F.rows_of(run, F.ANNOTATOR)]
        found = [r for r in found if r["kind"] == kind and {same, F.ANNOTATOR} <= set(r["reviews"])]
        row = start + i
        rows.append(
            [
                title,
                len(found),
                sum(r["action_certainty"] < 1 for r in found),
                sum(r["reviews"][same]["review"] != "sound" for r in found),
                sum(r["reviews"][F.ANNOTATOR]["review"] != "sound" for r in found),
                share("C", "B", row),
                share("D", "B", row),
                share("E", "B", row),
            ]
        )
    span = s.table(
        [
            "Kind of action",
            "Actions",
            "Flagged: samples disagree",
            "Flagged: review, same model",
            "Flagged: review, Sonnet 5.5",
            "Samples disagree",
            "Review, same model",
            "Review, stronger model",
        ],
        rows,
        {6: PCT, 7: PCT, 8: PCT},
    )
    s.bar(
        "Share flagged, by kind of action",
        span,
        [6, 7, 8],
        [LIGHT, NAVY, RED],
        y_title="share flagged",
        anchor_col=1,
        width=26,
        height=10,
    )
    s.ws.add_chart(s.ws._charts.pop(), f"A{span[2] + 2}")
    s.finish()


def samples_tab(wb: Workbook) -> None:
    s = Sheet(
        wb,
        "4 Sample count",
        "4. Do fewer samples do the same job?",
        "Actions flagged by any disagreement among the first 3, 5 or 10 samples.",
        "R1 train, R2 test (Haiku 5.5), R5 (gpt-4.1-mini)",
    )
    anchor = 9
    for title, runs in (("Haiku 5.5", F.UNSELECTED), ("gpt-4.1-mini", [F.MINI])):
        records = F.labelled([r for run in runs for r in F.decisions(run, F.ANNOTATOR)], "action")
        s.note(title, BOLD)
        s.row -= 1
        start = s.row + 1
        rows = []
        for i, n in enumerate((3, 5, 10)):
            st = F.subsample_summary(records, n)
            rows.append(
                [
                    f"first {n}",
                    st["flagged_wrong"],
                    st["wrong"],
                    st["flagged_right"],
                    st["right"],
                    share("B", "C", start + i),
                    share("D", "E", start + i),
                ]
            )
        span = s.table(
            [
                "Samples used",
                "Errors flagged",
                "Errors",
                "Right actions flagged",
                "Right actions",
                "Agent's own errors",
                "Right actions (false alarms)",
            ],
            rows,
            {6: PCT, 7: PCT},
        )
        s.bar(
            f"{title}: flagged by any disagreement",
            span,
            [6, 7],
            [NAVY, GREY],
            y_title="share flagged",
            top=0.6,
            anchor_col=anchor,
            width=13,
        )
        anchor += 9
    s.finish()


def outcome_rows(arms: list[tuple[str, list[dict], str]]) -> list[list]:
    rows = []
    for label, cases, field in arms:
        shares = [
            sum(c[field].count(o) / len(c[field]) for c in cases) / len(cases) for o in OUTCOMES
        ]
        rows.append([flat(label), len(cases), *shares, 1 - sum(shares)])
    return rows


OUTCOME_HEADER = ["Condition", "Cases", *OUTCOMES.values(), "another call"]
OUTCOME_FORMATS = {3: PCT, 4: PCT, 5: PCT, 6: PCT}


def replays_tab(wb: Workbook) -> None:
    s = Sheet(
        wb,
        "5 Replays",
        "5. Does telling the agent fix the error?",
        "The agent's next step at its own errors, replayed 10 times per case from the same state.",
        "R1 to R3 (Haiku 5.5), R5 (gpt-4.1-mini)",
    )
    panels = [
        (
            "Haiku 5.5, wrong item ID",
            F.HAIKU,
            "slip",
            {
                "control": "Nothing added",
                "verify": "Told to check",
                "feedback-claude-haiku-5-5": "Concern from the same model",
            },
        ),
        (
            "gpt-4.1-mini, misread request or policy",
            [F.MINI],
            "misreading",
            {
                "control": "Nothing added",
                "verify": "Told to check",
                f"feedback-{F.MINI_MODEL}": "Concern from the same model",
                f"feedback-{F.ANNOTATOR}": "Concern from Sonnet 5.5",
            },
        ),
    ]
    anchor = 8
    for title, runs, kind, arms in panels:
        s.note(title, BOLD)
        s.row -= 1
        data = [
            (label, [r for run in runs for r in F.replay_rows(run, arm, kind)], "after")
            for arm, label in arms.items()
        ]
        span = s.table(OUTCOME_HEADER, outcome_rows(data), OUTCOME_FORMATS)
        s.bar(
            title,
            span,
            [3, 4, 5, 6],
            [NAVY, LIGHT, RED, GREY],
            y_title="share of samples",
            stacked=True,
            anchor_col=anchor,
            width=14,
        )
        anchor += 9
    s.finish()


def handoff_tab(wb: Workbook) -> None:
    s = Sheet(
        wb,
        "6 Handoff",
        "6. What happens when the decision is handed to a stronger model?",
        "gpt-4.1-mini's flagged calls: the next step, by who decides. The supervisor takes 3 "
        "steps per case.",
        "R5 (gpt-4.1-mini), supervisor Sonnet 5.5",
    )
    handed = jsonl(F.MINI / f"handoff-{F.ANNOTATOR}.jsonl")
    for title, kind in (("At misreadings", "misreading"), ("At flagged right calls", "right")):
        s.note(title, BOLD)
        s.row -= 1
        arms = [
            ("Nothing added, agent decides", F.replay_rows(F.MINI, "control", kind), "after"),
            (
                "Concern returned, agent decides",
                F.replay_rows(F.MINI, f"feedback-{F.ANNOTATOR}", kind),
                "after",
            ),
            ("Handed over, Sonnet 5.5 decides", [r for r in handed if r["kind"] == kind], "steps"),
        ]
        arms = [a for a in arms if a[1]]
        span = s.table(OUTCOME_HEADER, outcome_rows(arms), OUTCOME_FORMATS)
        if kind == "misreading":
            s.bar(
                "Misreadings: the next step, by who decides",
                span,
                [3, 4, 5, 6],
                [NAVY, LIGHT, RED, GREY],
                y_title="share of next steps",
                stacked=True,
                anchor_col=8,
                width=15,
            )
        else:
            s.note(
                "At right calls the replay arms cover every right call sampled, the handoff arm "
                "only those the reviewer flagged, so the rows are not like for like."
            )
    s.finish()


def episodes_tab(wb: Workbook) -> None:
    s = Sheet(
        wb,
        "7 Episodes",
        "7. Does review inside the episode raise the pass rate?",
        "Full episodes with gpt-4.1-mini as the agent. Differences are matched by task and "
        "attempt, with a 95% interval from resampling tasks.",
        "R6 to R9 (in-episode runs)",
    )
    runs = [(code, F.RUNS / "inepisode" / name, text) for code, name, text in EPISODE_ORDER]
    runs = [r for r in runs if (r[1] / "episodes.jsonl").exists()]
    rows = []
    for code, run, text in runs:
        st = F.summary(run)
        rows.append(
            [
                f"{code}: {text}",
                st["episodes"],
                st["pass_rate"],
                st["reviews"],
                st["interruptions"],
                st["interrupted_episodes"],
                st["cost"],
                st["total_cost"],
            ]
        )
    s.note("Totals per condition", BOLD)
    s.row -= 1
    span = s.table(
        [
            "Condition",
            "Episodes",
            "Pass rate",
            "Reviews per episode",
            "Interruptions per episode",
            "Episodes interrupted",
            "Cost per episode",
            "Total cost",
        ],
        rows,
        {3: NUM3, 4: "0.00", 5: "0.00", 6: PCT, 7: USD, 8: "$0.00"},
    )
    complete = (span[0], span[1], span[1] + 2)
    s.bar(
        "Pass rate (complete runs)",
        complete,
        [3],
        [NAVY],
        y_title="pass rate",
        fmt=NUM3,
        anchor_col=10,
        width=13,
    )
    s.note("R9 stopped at 58 of 216 episodes when the API credits ran out. It is not a result.")
    s.note("Change in pass rate against another condition", BOLD)
    s.row -= 1
    base = runs[0][1]
    pairs = [(runs[i], base, "no review (R6)") for i in range(1, len(runs))]
    if len(runs) == 4:
        pairs.append((runs[3], runs[2][1], "concern returned (R8)"))
    rows = []
    for (code, run, _), against, name in pairs:
        diff, lo, hi, n, tasks = F.paired_difference(against, run)
        partial = " (partial)" if code.startswith("R9") else ""
        rows.append(
            [f"{code} against {name}{partial}", n, tasks, diff, lo, hi, diff - lo, hi - diff]
        )
    span = s.table(
        [
            "Comparison",
            "Matched episodes",
            "Tasks",
            "Change in pass rate",
            "95% low",
            "95% high",
            "Below",
            "Above",
        ],
        rows,
        dict.fromkeys(range(4, 9), "+0.000;-0.000"),
    )
    chart = s.bar(
        "Change in pass rate (95% interval)",
        span,
        [4],
        [RED],
        y_title="change in pass rate",
        fmt="+0.000;-0.000",
        top=None,
        anchor_col=10,
        width=17,
    )
    chart.y_axis.scaling.min = None
    chart.x_axis.tickLblPos = "low"
    ws = s.ws

    def ref(column: int) -> NumDataSource:
        return NumDataSource(
            numRef=NumRef(f=Reference(ws, min_col=column, min_row=span[1], max_row=span[2]))
        )

    chart.series[0].errBars = ErrorBars(
        errDir="y", errBarType="both", errValType="cust", plus=ref(8), minus=ref(7)
    )
    s.finish()


# ---------- data tabs, grouped by run ----------


def action_tab(wb: Workbook, code: str, run: Path, text: str) -> None:
    rows = F.rows_of(run, F.ANNOTATOR)
    models = sorted({m for r in rows for m in r["reviews"]})
    s = Sheet(
        wb,
        f"{code} actions",
        f"{code}: {text}. Labelled actions",
        "One row per executed action up to the first wrong one. Agreement is the largest share "
        "of the 10 samples.",
        str(run),
    )
    out = []
    for r in rows:
        d = r["decision"]
        out.append(
            [
                d.task_id,
                d.trial,
                d.decision_index,
                d.chosen_tool,
                r["kind"],
                int(d.step_label),
                r["action_certainty"],
                r["plan_certainty"],
                *(r["reviews"].get(m, {}).get("review", "") for m in models),
            ]
        )
    span = s.table(
        [
            "Task",
            "Attempt",
            "Step",
            "Tool called",
            "Kind (annotator)",
            "Wrong (1 = yes)",
            "Action agreement",
            "Plan agreement",
            *(f"Review: {m}" for m in models),
        ],
        out,
        {7: "0.00", 8: "0.00"},
    )
    s.ws.freeze_panes = s.ws.cell(span[1], 1)
    s.ws.auto_filter.ref = f"A{span[0]}:{get_column_letter(8 + len(models))}{span[2]}"
    s.finish()
    s.ws.column_dimensions["A"].width = 10


def replay_tab(wb: Workbook, code: str, run: Path, text: str) -> None:
    paths = sorted(run.glob("intervene-*.jsonl"))
    if not paths:
        return
    s = Sheet(
        wb,
        f"{code} replays",
        f"{code}: {text}. Replays from a fixed state",
        "One row per case and condition: how many of the fresh samples made each kind of step.",
        str(run),
    )
    out = []
    for path in paths:
        for r in jsonl(path):
            after = Counter(r["after"])
            known = [after[o] for o in OUTCOMES]
            out.append(
                [
                    r["task_id"],
                    r["trial"],
                    r["decision_index"],
                    r["kind"],
                    r["intervention"],
                    len(r["after"]),
                    *known,
                    len(r["after"]) - sum(known),
                ]
            )
    span = s.table(
        ["Task", "Attempt", "Step", "Kind", "Condition", "Samples", *OUTCOMES.values(), "other"],
        out,
    )
    s.ws.freeze_panes = s.ws.cell(span[1], 1)
    s.ws.auto_filter.ref = f"A{span[0]}:J{span[2]}"
    s.finish()
    s.ws.column_dimensions["A"].width = 10


def handoff_data_tab(wb: Workbook, code: str, run: Path, text: str) -> None:
    path = run / f"handoff-{F.ANNOTATOR}.jsonl"
    if not path.exists():
        return
    s = Sheet(
        wb,
        f"{code} handoff",
        f"{code}: {text}. Flagged calls handed to Sonnet 5.5",
        "One row per case. The supervisor took the step 3 times from the same state.",
        str(run),
    )
    out = [
        [r["case"], r["kind"], *r["decisions"], *(OUTCOMES.get(x, x) for x in r["steps"])]
        for r in jsonl(path)
    ]
    span = s.table(
        ["Case", "Kind", "Ruling 1", "Ruling 2", "Ruling 3", "Step 1", "Step 2", "Step 3"], out
    )
    s.ws.freeze_panes = s.ws.cell(span[1], 1)
    s.finish()
    s.ws.column_dimensions["A"].width = 12


def episode_data_tab(wb: Workbook, code: str, name: str, text: str) -> None:
    path = F.RUNS / "inepisode" / name / "episodes.jsonl"
    if not path.exists():
        return
    s = Sheet(
        wb,
        f"{code} episodes",
        f"{code}: {text}. Episodes",
        "One row per episode. An episode passes when the reward is 1.",
        str(path.parent),
    )
    rows = sorted(jsonl(path), key=lambda e: (int(e["task_id"]), e["trial"]))
    out = [
        [
            e["task_id"],
            e["trial"],
            int(e["reward"] >= 1),
            e["decisions"],
            e.get("reviews", 0),
            e.get("interruptions", 0),
            e.get("handoffs", 0),
            e["agent_cost_usd"] + e.get("sample_cost_usd", 0.0),
            e["user_cost_usd"],
            e.get("review_cost_usd", 0.0),
            e.get("handoff_cost_usd", 0.0),
        ]
        for e in rows
    ]
    span = s.table(
        [
            "Task",
            "Attempt",
            "Passed (1 = yes)",
            "Decisions",
            "Reviews",
            "Interruptions",
            "Handoffs",
            "Agent cost",
            "Customer cost",
            "Review cost",
            "Handoff cost",
        ],
        out,
        dict.fromkeys(range(8, 12), USD),
    )
    s.ws.freeze_panes = s.ws.cell(span[1], 1)
    s.ws.auto_filter.ref = f"A{span[0]}:K{span[2]}"
    s.finish()
    s.ws.column_dimensions["A"].width = 10


def contents_tab(wb: Workbook) -> None:
    ws = wb.active
    ws.title = "Contents"
    ws.sheet_view.showGridLines = False
    ws.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)
    ws.page_setup.fitToHeight = 0
    ws["A1"], ws["A1"].font = "MIE498 results workbook (December 4)", TITLE
    ws["A2"] = (
        "Summary tabs follow the order of the work. Data tabs follow, grouped by run in the "
        "order the runs were made. Every number is computed from the run files."
    )
    ws["A2"].font = BODY
    for c, text in enumerate(("Tab", "What it holds"), 1):
        cell = ws.cell(4, c, text)
        cell.font, cell.fill = HEAD_FONT, HEAD_FILL
    row = 5
    for sheet in wb.worksheets[1:]:
        cell = ws.cell(row, 1, sheet.title)
        cell.hyperlink = f"#'{sheet.title}'!A1"
        cell.font = Font(name=FACE, size=12, color=NAVY, underline="single")
        ws.cell(row, 2, sheet["A1"].value).font = BODY
        row += 1
    ws.column_dimensions["A"].width = 26
    ws.column_dimensions["B"].width = 90


def main() -> None:
    wb = Workbook()
    for build in (
        certainty_tab,
        sources_tab,
        kinds_tab,
        samples_tab,
        replays_tab,
        handoff_tab,
        episodes_tab,
    ):
        build(wb)
    for code, run, text in RUN_ORDER:
        action_tab(wb, code, run, text)
        replay_tab(wb, code, run, text)
        handoff_data_tab(wb, code, run, text)
    for code, name, text in EPISODE_ORDER:
        episode_data_tab(wb, code, name, text)
    contents_tab(wb)
    out = HERE / "results-dec4.xlsx"
    wb.save(out)
    print(f"wrote {out} with {len(wb.worksheets)} tabs")


if __name__ == "__main__":
    main()
