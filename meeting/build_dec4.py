"""Build the December 4 meeting document: uv run --with python-docx python meeting/build_dec4.py

A short version of report/build_report.py for sharing on screen, in the layout of the earlier
meeting documents. Figures come from meeting/nov27_figures.py. Writes
meeting/progress-and-plan-dec4.docx.
"""

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).parent
FONT = "EB Garamond"


def set_font(style, size: int, bold: bool = False) -> None:
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)
    fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(attr), FONT)


doc = Document()
for section in doc.sections:
    section.left_margin = section.right_margin = Inches(1)
    section.top_margin = section.bottom_margin = Inches(1)
set_font(doc.styles["Normal"], 12)
set_font(doc.styles["List Bullet"], 12)
for name in ("Title", "Heading 1"):
    set_font(doc.styles[name], 14, bold=True)


def h(text: str) -> None:
    doc.add_heading(text, level=1)


def p(text: str) -> None:
    doc.add_paragraph(text)


def b(text: str) -> None:
    doc.add_paragraph(text, style="List Bullet")


def img(name: str, width: float = 6.3) -> None:
    doc.add_picture(str(HERE / name), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


def table(rows: list[tuple[str, ...]]) -> None:
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            cell = t.cell(i, j)
            cell.text = text
            for run in cell.paragraphs[0].runs:
                run.font.bold = i == 0


title_style = doc.styles["Title"].element.pPr
for border in title_style.findall(qn("w:pBdr")):  # the template's blue rule under the title
    title_style.remove(border)
doc.add_heading("MIE498: progress and report plan (December 4)", level=0)

h("Where I am")
p(
    "I measured uncertainty the way we discussed, found it is weak for a specific reason, "
    "found a signal that detects errors better, and found that detecting an error does not "
    "fix it. The question has moved from how to measure uncertainty to who should hold the "
    "decision once a call is flagged."
)

h("What changed from the proposal")
b("One agent, not a swarm, following the October 9 meeting.")
b("One definition of uncertainty: agreement between ten samples of the agent's next action.")
b("The memory thread is dropped. Hypotheses H1 (swarms) and H4 (memory) go with it.")
b(
    "The three conditions stay: the agent alone, escalating to a stronger model, and "
    "escalating to a human."
)

h("Finding 1: sampling misses misreadings")
img("dec3-1-kinds.png")
p(
    "Agreement between samples gives an AUROC of 0.61 on Haiku 5.5 and 0.60 on gpt-4.1-mini. "
    "It catches wrong item IDs about half the time (6 of 12). It catches misreadings of the "
    "request or the policy almost never (0 of 7, and 10 of 31 on the weaker agent), because "
    "the agent misreads the same way in every sample."
)

h("Finding 2: a stronger reviewer catches them")
p(
    "A second model reads the policy, the conversation and the proposed call, and answers "
    "sound, unsure or wrong. The prompt is fixed and it never sees the answer key."
)
table(
    [
        ("Signal", "Misreadings caught (weaker agent)", "Right actions flagged"),
        ("Samples disagree", "10 of 31", "12%"),
        ("Review by the same model", "22 of 31", "28%"),
        ("Review by Sonnet 5.5", "28 of 31", "18%"),
    ]
)

h("Finding 3: detection did not become passed tasks")
img("dec3-4-episodes.png")
p(
    "With the reviewer inside full episodes and its concern returned to the agent, the pass "
    "rate went from 0.608 to 0.667. Matched by task and attempt that is +0.032, with a 95% "
    "interval of -0.037 to +0.102. I traced every interruption to see why."
)
b(
    "About half of the failures contain no wrong call (52 of 113), so a reviewer of calls cannot see them."
)
b(
    "The agent executes about 40% of the wrong calls the reviewer objects to (27 of 66). When "
    "it switches to the right call, the episode usually passes (20 of 25)."
)
b("A reviewer of the same model calls about half of the wrong calls sound (50 of 109).")

h("First test: hand the decision to someone else")
img("dec4-1-handoff.png", 5.6)
p(
    "I built the next condition. A flagged call goes to a supervisor, and the agent has to "
    "carry out its ruling. With Sonnet 5.5 as supervisor at the same 28 misreadings, the "
    "wrong call drops to 5%. But the supervisor makes the right call only 7% of the time. In "
    "88% of its steps it pauses, usually to ask the customer."
)
p(
    "The full-episode run of this condition stopped at 58 of 216 episodes when the API "
    "credits ran out. It is not a result yet. I also built a page on which a person rules on "
    "40 flagged calls; nobody has used it yet."
)

h("What the literature says about these findings")
b(
    "Errors that are identical across samples are known for question answering (Tan et al., EMNLP 2025)."
)
b(
    "An AUROC near 0.6 on tau2-bench retail is what two 2026 papers report for other "
    "uncertainty signals."
)
b(
    "Two 2026 papers put a reviewer in front of tool calls on tau2-bench. One reports a "
    "nearly flat retail result, like mine."
)
b(
    "I did not find a measurement of how often an agent executes a call its reviewer flagged, "
    "or of what a stronger model does with a decision handed to it."
)

h("What this does not yet show")
b(
    "No whole-episode comparison has an interval that excludes zero. Two attempts at the same task disagree 22% of the time."
)
b("The counts are small: 19 errors on one agent and 31 on the other, in one domain.")
b(
    "All error kinds come from a model annotator. Two annotators agree poorly (kappa 0.17). Nothing is hand-labelled."
)
b("Numbers I quote from other papers are not yet checked against the PDFs.")

h("Plan for the progress report")
p("About 10 pages. A first draft exists.")
b("Problem and scope (1 page): the proposal's question and what narrowed.")
b(
    "Related work (2 pages): uncertainty estimation, one model checking another, deferral, and the benchmark's reliability."
)
b(
    "Method (1.5 pages): the task, the uncertainty measure, the labels and audit, the reviewer, fixed-state tests and matched episodes."
)
b("Results (3.5 pages): the three findings above and the first handoff test.")
b("Limits and next steps (1.5 pages).")

h("Questions for Prof. Cohen: scope")
b(
    "Is agent, reviewer and supervisor an acceptable scope, with the swarm and memory threads dropped?"
)
b(
    "You asked for one definition of uncertainty. Is comparing a reviewer against self-consistency acceptable?"
)
b(
    "Is 'known for question answering, measured here in a tool-calling agent' enough of a contribution at this stage?"
)
b("Who should the human be: a supervisor who reads the transcript, or the customer?")

h("Questions for Prof. Cohen: technical depth")
b("Uncertainty: is AUROC enough, or do you want calibration (expected calibration error) as well?")
b(
    "Statistics: is a paired difference with a task-level bootstrap enough, or do you want a power analysis?"
)
b("Deferral: should I frame results as a risk-coverage curve, and go as far as learning to defer?")
b("Sequential structure: I score up to the first wrong action. Is that acceptable if stated?")
b("Labels: how many hand-labelled errors, at what agreement, would validate the model annotator?")
b(
    "Mechanism: do I need to explain why the agent ignores the concern, or is measuring the rate enough?"
)
b("Breadth or depth: a second domain, or one domain with human labels and a human condition?")

h("Next term")
b("Finish the supervisor condition in full episodes.")
b("Run the human condition, with me as the first human.")
b("Hand-label a sample of the audit.")
b("Classify the failures that contain no wrong call.")

h("Practical")
b("When is the report due, and can I send a draft a week before?")
b("Does the lab have API credits? The last run stopped a quarter of the way through.")
b("Is there work from your group on self-consistency that I should cite?")

out = HERE / "progress-and-plan-dec4.docx"
doc.save(out)
print(f"wrote {out}")
