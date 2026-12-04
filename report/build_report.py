"""Build the progress report as a .docx: uv run --with python-docx python report/build_report.py

Draft 4 (ten pages of body), in the voice described in report/STYLE.md, with the structure set after the December 4
meeting: a stated research question, a section that
defines the setting and every count, and one block per experiment (question, setup, result,
answer). The numbers in the text are the printed output of scripts/signals.py,
scripts/subsample.py, scripts/intervene.py, scripts/inepisode.py, scripts/trace.py and
scripts/handoff.py on the archived runs, and are also in meeting/results-dec4.xlsx. Figures come
from meeting/nov27_figures.py. Numbers quoted from other papers were read through a fetch tool
and are listed in report/TO_CHECK.md until checked against the PDFs.
Writes report/progress-report-draft4.docx.
"""

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).parent
FIGURES = HERE.parent / "meeting"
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


def lede(text: str) -> None:
    """The section's claim, in bold, before its evidence."""
    doc.add_paragraph().add_run(text).bold = True


def b(text: str) -> None:
    doc.add_paragraph(text, style="List Bullet")


def img(name: str, caption: str, width: float = 4.5) -> None:
    doc.add_picture(str(FIGURES / name), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    note = doc.add_paragraph()
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    note.add_run(caption).italic = True


def table(rows: list[tuple[str, ...]], widths: tuple[float, ...] | None = None) -> None:
    """A grid table. `widths` are column widths in inches, summing to at most 6.5."""
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.autofit = widths is None
    for column, width in zip(t.columns, widths or (), strict=False):
        column.width = Inches(width)
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            cell = t.cell(i, j)
            cell.text = text
            if widths:
                cell.width = Inches(widths[j])
            for run in cell.paragraphs[0].runs:
                run.font.name = FONT
                run.font.size = Pt(10)
                run.bold = i == 0
    doc.add_paragraph()


def run_in(label: str, text: str) -> None:
    """A paragraph that opens with a bold label: Question, Setup, Result, Answer."""
    para = doc.add_paragraph()
    para.add_run(f"{label}. ").bold = True
    para.add_run(text)


def h2(text: str) -> None:
    para = doc.add_paragraph()
    run = para.add_run(text)
    run.bold = True
    para.paragraph_format.space_before = Pt(8)
    para.paragraph_format.keep_with_next = True


title_style = doc.styles["Title"].element.pPr
for border in title_style.findall(qn("w:pBdr")):
    title_style.remove(border)

doc.add_heading("When should an agent hand a decision to someone else?", level=0)
p("MIE498 progress report, draft 4. Shaan Jain. Supervisor: Prof. Eldan Cohen. December 2026.")

h("Summary")
p(
    "My question is whether the actions a tool-calling agent is about to get wrong can be "
    "detected before they execute, and who should make the next decision once one is "
    "flagged. I study one customer-service agent on the retail tasks of tau2-bench [1]."
)
p(
    "I started the term expecting that the hard part would be measuring uncertainty, and that "
    "once an error was detected the rest would follow. The data says roughly the opposite. "
    "Disagreement between ten samples of the agent's next action identifies wrong actions "
    "only weakly (AUROC 0.61 and 0.60 on two agents), because when the agent misreads the "
    "request or the policy it misreads the same way in every sample. A second model that "
    "reads the proposed call catches most of those, 28 of 31 on the weaker agent against 10 "
    "of 31 for sampling. What did not follow is the fix. Returning the reviewer's concern to "
    "the agent moves the pass rate by +0.032 (95% interval -0.037 to +0.102), and handing the "
    "call to a stronger model removes the wrong call without producing the right one (7% of "
    "the time). No whole-episode comparison so far has an interval that excludes zero."
)

h("1. Problem and research question")
p(
    "During my internship as a forward-deployed engineer, most of the blockers I saw on agent "
    "deployments were not about what the model could do. As the work handed to an agent gets "
    'more abstract (what used to be "do this narrow task" is now "own this workstream"), the '
    "question that actually decides whether a team trusts it is when the agent should stop "
    "and involve someone else. An agent that never asks makes expensive mistakes, and one "
    "that always asks saves nobody any work."
)
run_in(
    "Research question",
    "For a tool-calling agent, can the actions it is about to get wrong be detected before "
    "they execute, and once an action is flagged, who should make the next decision: the agent "
    "itself, a stronger model, or a human?",
)
p(
    "This breaks into nine smaller questions. I answered six this term, and three remain for "
    "the second term."
)
table(
    [
        ("", "Question", "Status"),
        (
            "Q1",
            "Does disagreement between samples of the agent's next action identify its wrong actions?",
            "Answered: weakly (4.1)",
        ),
        ("Q2", "Which kinds of error does sampling miss, and why?", "Answered (4.2)"),
        (
            "Q3",
            "Does a second model reviewing the call catch what sampling misses, and must it be stronger than the agent?",
            "Answered (4.3)",
        ),
        (
            "Q4",
            "When the reviewer's concern is returned to the agent, does the agent correct the call?",
            "Answered: depends on the kind of error (4.4)",
        ),
        (
            "Q5",
            "Does review inside full episodes raise the task pass rate, and at what cost?",
            "Answered: no measurable gain (4.5)",
        ),
        (
            "Q6",
            "When a flagged call is handed to a stronger model instead, what does that model do?",
            "First test done (4.6)",
        ),
        (
            "Q7",
            "If the agent and the reviewer iterate until the reviewer accepts, is the accepted call correct, and how many rounds does it take?",
            "Planned (section 6)",
        ),
        (
            "Q8",
            "Is a weak agent with a strong reviewer or supervisor cheaper than the strong model doing the whole task?",
            "Planned (section 6)",
        ),
        (
            "Q9",
            "What does a human do with a flagged call, and how long does it take?",
            "Test bench built (section 6)",
        ),
    ],
    (0.45, 4.25, 1.8),
)
h2("1.1 Changes from the proposal")
p(
    "My proposal asked how swarms of agents model uncertainty, under three conditions: "
    "alone, escalating to a stronger model, and escalating to a human. I have narrowed it "
    "to one agent rather than a swarm, because, as Prof. Cohen pointed out on October 9, a "
    "multi-agent setting and human intervention together confound what is being measured. I "
    "use one definition of uncertainty, self-consistency over the agent's own next action "
    "(section 3.2), and the reviewer in section 4.3 is a different error signal that I "
    "compare against it. The memory thread is dropped, along with hypotheses H1 and H4. Of "
    "the three conditions, the first is measured, the second is partly measured, and the "
    "third (the human) is built but has not been run."
)

h("2. Related work")
p(
    "Self-consistency was introduced to improve accuracy by voting over sampled reasoning "
    "paths [3] and has become a standard black-box confidence signal [7]. Semantic entropy "
    "[4, 5] and SelfCheckGPT [6] extend it, and all of them rest on one premise: what a model "
    "knows it reproduces consistently, and what it invents diverges. Tan et al. name the "
    "exception, the self-consistent error, and show on question answering that it does not "
    "shrink as models grow [9]. My answer to Q2 is that same failure in a tool-calling agent. "
    "The published numbers on this benchmark look like mine: AUROCs of 0.58 to 0.60 for "
    "likelihood, entropy and verbalised confidence [11], and 0.53 to 0.62 for semantic "
    "entropy [12]."
)
p(
    "On whether one model can check another, self-correction works when the feedback is "
    "reliable and external [15], and judges share blind spots with models similar to them "
    "[16]. Two 2026 papers put a second-model reviewer in front of tool calls on tau2-bench "
    "[17, 18], so the design itself is not new, and SABER shows that state-changing calls are "
    "where episodes are decided [19], which is why I review only those. Detecting an error "
    "and getting the model to act on it are separate problems, however. Models resist "
    "correct, targeted feedback, most of all when they were confident [20], and the AI "
    "control literature avoids advising the agent at all: a flagged action is deferred to a "
    "trusted model or audited with scarce human labour [22, 23]."
)
p(
    "Deferral has a theory, though it was built for a simpler problem. Selective "
    "classification trades coverage (the share of cases a model handles itself) against the "
    "error on those cases [24, 25], learning to defer adds that the value of handing off "
    "depends on who receives the case [26, 27], and model cascades send hard queries to a "
    "costlier model to save money [38, 39]. All of these assume one prediction with one "
    "label, whereas an episode here has several irreversible steps and a third option, asking "
    "the customer. The benchmark is also noisy: its authors found errors by their own user "
    "simulator in 40% of retail conversations [2], which is why every pass-rate difference "
    "here comes with an interval [33]. In the papers I opened I did not find a measurement of "
    "how often an agent executes a call its reviewer objected to, or of what a stronger model "
    "does with a decision handed to it."
)

h("3. Setting and definitions")
h2("3.1 The task")
p(
    "I use the retail domain of tau2-bench (package tau2, data version 1.0.1). In each task a "
    "simulated customer, played by GPT-4.1 following written instructions the agent cannot "
    "see, contacts an online store to cancel, modify, return or exchange an order. The agent "
    "has the store's written policy and a set of tools, some of which read the database and "
    "some of which write to it. An episode is one full conversation, and it passes when the "
    "final database equals the task's goal state. Each task also has an answer key, which is "
    "the list of write calls, with exact arguments, that a correct agent makes. I run two "
    "agents. Claude Haiku 5.5 passes 90% of episodes on the training tasks, which leaves "
    "very few errors to study, so I added GPT-4.1 mini, which is weaker (67%). All sampling "
    "is at temperature 1.0."
)
table(
    [
        ("Run", "Agent", "Tasks x attempts", "Episodes", "Used for"),
        ("R1", "Haiku 5.5, 10 samples", "72 training x 2", "144", "Q1 to Q4"),
        ("R2", "Haiku 5.5, 10 samples", "39 held-out x 2", "78", "Q1 to Q4"),
        (
            "R3",
            "Haiku 5.5, 10 samples",
            "28 chosen training x 6",
            "166",
            "Q2 to Q4",
        ),
        ("R5", "GPT-4.1 mini, 10 samples", "72 training x 2", "144", "Q1 to Q4, Q6"),
        ("R6", "GPT-4.1 mini, no review", "72 training x 4", "288", "Q5 baseline"),
        ("R7", "GPT-4.1 mini, same-model reviewer", "72 training x 4", "288", "Q5"),
        ("R8", "GPT-4.1 mini, Sonnet 5.5 reviewer", "72 training x 3", "216", "Q5"),
        (
            "R9",
            "GPT-4.1 mini, handoff to Sonnet 5.5",
            "20 tasks so far",
            "58 of 216",
            "Q6, incomplete",
        ),
    ],
    (0.45, 2.6, 1.6, 0.8, 1.05),
)
p(
    "Table 1. Runs behind this report. R3 uses tasks picked because an earlier run showed an "
    "error or a disagreement on them, so I use it to count kinds of error and never to "
    "estimate a rate over all tasks. R4, a run that tested asking the customer a question, "
    "is not used here."
)
h2("3.2 Definitions")
table(
    [
        ("Term", "Definition"),
        (
            "Decision point",
            "A step at which the agent is about to make a write call or transfer the customer to a human. Read calls and plain replies are not decision points.",
        ),
        (
            "Agreement",
            "At each decision point I draw N = 10 fresh samples of the agent's next step. Agreement is the largest number of samples that make the same call (the same tool with the same arguments), divided by N. If 7 of 10 samples make the same call, agreement is 0.7. Uncertainty U is 1 minus agreement.",
        ),
        (
            "Flag (sampling)",
            "Unless stated, a decision is flagged when any sample disagrees (agreement below 1.0). This is the most sensitive threshold. Section 4.1 also reports stricter ones.",
        ),
        (
            "Wrong action",
            "An executed write call that matches no unused call in the answer key. I label actions only up to the first wrong one in an episode, because after it the state no longer matches the key.",
        ),
        (
            "Agent's own error",
            "A wrong action that a model annotator attributes to the agent rather than to the benchmark. There are two kinds, below.",
        ),
        (
            "Wrong identifier",
            "The agent told the customer the right plan, then made a call with a different value. Example: it proposed the XL shirt, the customer agreed, and the call used the item ID of the XXL.",
        ),
        (
            "Misreading",
            "The call is inconsistent with what the customer asked or with the written policy. Example: the policy says a refund goes to the original payment method, the customer asked for another one, and the agent agreed and made the call.",
        ),
        (
            "Benchmark error",
            "A wrong action the annotator attributes to the simulated customer departing from its instructions, to the answer key, or to my labelling. Excluded from the agent's errors.",
        ),
        (
            "Reviewer",
            "A second model that reads the policy, the conversation and the proposed call, and answers sound, unsure or wrong with a reason. It never sees the answer key. Anything other than sound is a flag, and a flag on a right action is a false alarm.",
        ),
    ],
    (1.35, 5.15),
)
p(
    'Table 2. Definitions. A count such as "6 of 12" always means that of 12 actions of the '
    "stated kind, the signal flagged 6. It is a count of flagged actions and not a level of "
    "uncertainty."
)
h2("3.3 The three conditions")
p(
    "In the first condition the agent is alone and its call is executed as proposed. In the "
    "second, review with feedback, the reviewer reads each write call before it executes, "
    "and if it flags the call its reason is added to the agent's instructions and the "
    "agent's next step is drawn again. That step is executed whatever it is, so the agent "
    "keeps the decision, and this is a single round of feedback and not a loop. In the "
    "third, handoff, a flagged call goes to a supervisor (here a stronger model) that takes "
    "the step itself: it can approve the call, replace it, or hold it and reply to the "
    "customer."
)
h2("3.4 Testing an intervention")
p(
    "Whole episodes are noisy: two attempts at the same task under the same condition "
    "disagree on pass or fail 22% of the time, so a small effect disappears. Thus I test in "
    "two stages. First, at a fixed state, I rebuild the conversation up to the moment before "
    "a labelled action, apply the intervention, and draw the next step 10 times, against 10 "
    "fresh draws with nothing added (the control). Each next step is scored as the right "
    "call, a pause (the agent asks the customer or looks something up), the same wrong call, "
    "or another call. Second, in full episodes, I compare pass rates on the same tasks and "
    "attempts, with a 95% interval from resampling tasks 5,000 times [33]. A call is correct "
    "only if it matches the answer key, which neither the agent nor the reviewer ever sees. I "
    "never count a call as fixed because a model says it is."
)

h("4. Experiments")
h2("4.1 Sampling as an error signal (Q1)")
run_in(
    "Question",
    "Does disagreement between samples of the agent's next action identify its wrong actions?",
)
run_in(
    "Setup",
    "Runs R1, R2 and R5. For every labelled action I compute agreement over 10 samples and "
    "ask how well it separates the agent's own errors from its right actions. I use AUROC "
    "(the probability that a randomly chosen error has lower agreement than a randomly "
    "chosen right action) because it needs no threshold, so it does not depend on a number I "
    "tuned. A value of 0.5 is chance.",
)
img(
    "nov27-1-certainty.png",
    "Figure 1. Haiku 5.5, runs R1 and R2. Each bar is the share of decisions at that level of "
    'agreement that were wrong. "6 of 314" means that 314 actions had all 10 samples agree '
    "and 6 of those were wrong. The right panel repeats this for the plan the agent proposes "
    "to the customer before acting.",
    3.9,
)
run_in(
    "Result",
    "AUROC is 0.61 (95% interval 0.48 to 0.82) on Haiku 5.5 and 0.60 (0.51 to 0.69) on "
    "GPT-4.1 mini. Lower agreement does go with more errors, as Figure 1 shows, but most of "
    "the errors sit where all 10 samples agree, including 6 of Haiku's 8 errors in R1 and R2. "
    "Table 3 shows what each threshold flags.",
)
table(
    [
        (
            "Flag when",
            "Haiku: errors",
            "Haiku: right actions",
            "Mini: errors",
            "Mini: right actions",
        ),
        ("Any sample disagrees", "6 of 19", "34 of 613 (6%)", "10 of 31", "13 of 109 (12%)"),
        (
            "7 or fewer agree (below 80%)",
            "4 of 19",
            "11 of 613 (2%)",
            "4 of 31",
            "9 of 109 (8%)",
        ),
        ("5 or fewer of 10 agree", "1 of 19", "0 of 613", "1 of 31", "2 of 109 (2%)"),
    ],
    (1.9, 0.95, 1.3, 0.95, 1.4),
)
p(
    "Table 3. The agent's own errors and right actions flagged at three thresholds. Haiku: "
    "runs R1 to R3. Mini: run R5. Taking fewer samples does not rescue it either, since on "
    "the weaker agent the first 3, 5 and 10 samples flag 5, 8 and 10 of the 31 errors."
)
run_in(
    "Answer",
    "Weakly. Even the most sensitive threshold catches about a third of the errors, and an "
    "80% threshold catches 4 of 19 and 4 of 31. I expected better than this going in. The "
    "AUROC is in line with what others report on this benchmark using different signals "
    "[11, 12], so as far as I can tell it is a property of the setting rather than of my "
    "implementation.",
)

h2("4.2 The errors sampling misses (Q2)")
run_in("Question", "Which kinds of error does sampling miss, and why?")
run_in(
    "Setup",
    "The same runs plus R3. A model annotator (Sonnet 5.5, with a rubric I fixed before "
    "reading any of its labels) classifies each wrong action as a wrong identifier, a "
    "misreading, or a benchmark error. I then count how many errors of each kind sampling "
    "flags, with any disagreement as the flag.",
)
img(
    "dec3-1-kinds.png",
    "Figure 2. Share of actions each signal flags. First three panels: the agent's own errors "
    "by kind. Last two panels: right actions, where a flag is a false alarm. The labels give "
    'counts, for example "6 of 12" is 12 wrong-identifier errors of which 6 were flagged. '
    "Light blue is sampling. Dark blue and red are the reviewers of section 4.3.",
)
run_in(
    "Result",
    "Haiku made 19 errors of its own, 12 wrong identifiers and 7 misreadings. Sampling "
    "flagged 6 of the 12 wrong identifiers and none of the 7 misreadings. All 31 of the "
    "weaker agent's errors were misreadings, and sampling flagged 10 of them.",
)
run_in(
    "Answer",
    "Sampling misses misreadings. A wrong identifier is a slip, so when the step is drawn "
    "again the agent often picks a different value and the disagreement shows up. A "
    "misreading is different, because it is a belief about what the customer wants or what "
    "the policy allows, and every sample acts on that same belief. The agent looks certain "
    "because it is certain. This is the self-consistent error of [9], and it is the main "
    "reason the AUROC in 4.1 is low.",
)

h2("4.3 A second model as reviewer (Q3)")
run_in(
    "Question",
    "Does a second model reviewing the call catch what sampling misses, and must it be "
    "stronger than the agent?",
)
run_in(
    "Setup",
    "The same labelled actions. If the problem is a belief shared by every sample, more "
    "samples cannot help, so the check has to come from a reader that starts from the policy "
    "and the conversation rather than from the agent's own reasoning. A reviewer (section "
    "3.2) does this, with a prompt I fixed before reading any of its answers. I run it once "
    "with the same model as the agent and once with a stronger model, Sonnet 5.5, so that the "
    "value of a second look can be told apart from the value of a better reader.",
)
run_in(
    "Result",
    "Both reviewers catch every wrong identifier. On misreadings the stronger reviewer "
    "catches 6 of 7 and 28 of 31, the same-model reviewer 2 of 7 and 22 of 31, and sampling 0 "
    "of 7 and 10 of 31. On the weaker agent both reviewers flag more right actions than "
    "sampling does (28% and 18%, against 12%). The counts are in Figure 2.",
)
run_in(
    "Answer",
    "Yes. A reviewer catches most of what sampling misses, a reviewer of the same model "
    "already helps, and a stronger one helps more while raising fewer false alarms. It is "
    "not free, since it objects to between 18% and 28% of the weaker agent's right actions. "
    "What I have not separated yet is whether the stronger reviewer wins because it is a "
    "better model or simply because it reads the conversation fresh.",
)

h2("4.4 Returning the concern to the agent (Q4)")
run_in(
    "Question",
    "When the reviewer's concern is returned to the agent, does the agent correct the call?",
)
run_in(
    "Setup",
    "Fixed-state replays (section 3.4) at the agent's own errors. There are three "
    "interventions, each compared with a control: an instruction to check the call, the "
    "same-model reviewer's reason, and the stronger reviewer's reason. I draw 10 next steps "
    "per state.",
)
img(
    "dec3-2-replays.png",
    "Figure 3. The agent's next step at its own errors, as a share of 10 fresh samples per "
    "state. Dark blue: the answer-key call. Light blue: a pause to ask or look something up. "
    "The remainder is a wrong call. The number of states under each bar differs because a "
    "reviewer's reason exists only at the states that reviewer flagged.",
)
run_in(
    "Result",
    "At Haiku's 12 wrong identifiers the right call comes 5% of the time with nothing added, "
    "35% when the agent is told to check, and 86% when it is shown the reviewer's reason. "
    "Misreadings behave differently. At the weaker agent's misreadings the right call comes "
    "16% of the time with nothing added and 28% when the agent is shown the stronger "
    "reviewer's reason (28 states), and in that last case it pauses 48% of the time and "
    "repeats the same wrong call 19%.",
)
run_in(
    "Answer",
    "It depends on the kind of error. Feedback fixes a wrong identifier, perhaps because the "
    "reviewer can point at the exact value and the agent has no stake in the wrong one. A "
    "misreading is not fixed. The concern mostly turns the wrong call into a pause, which is "
    "safer than executing it but is not the same thing as getting the task right.",
)

h2("4.5 Review inside full episodes (Q5)")
run_in(
    "Question",
    "Does review inside full episodes raise the task pass rate, and at what cost?",
)
run_in(
    "Setup",
    "Runs R6, R7 and R8: the weaker agent on the 72 training tasks with no review, with a "
    "same-model reviewer, and with Sonnet 5.5 as the reviewer, all under the "
    "review-with-feedback condition of section 3.3. There is one sample per decision here, "
    "so the agent is the benchmark's plain agent plus the reviewer. I compare pass rates on "
    "matched tasks and attempts.",
)
table(
    [
        (
            "Condition",
            "Episodes",
            "Pass rate",
            "Change against no review (95% interval)",
            "Flags per episode",
            "Cost per episode",
            "Cost per pass",
        ),
        ("No review (R6)", "288", "0.608", "", "", "$0.030", "$0.049"),
        (
            "Review, same model (R7)",
            "288",
            "0.635",
            "+0.028 (-0.045 to +0.097)",
            "0.56",
            "$0.036",
            "$0.056",
        ),
        (
            "Review, Sonnet 5.5 (R8)",
            "216",
            "0.667",
            "+0.032 (-0.037 to +0.102)",
            "0.51",
            "$0.058",
            "$0.087",
        ),
    ],
    (1.6, 0.7, 0.7, 1.75, 0.6, 0.6, 0.55),
)
p(
    "Table 4. Review inside full episodes. Cost is API "
    "spend on the agent, the simulated customer and the reviewer."
)
run_in(
    "Result",
    "Both intervals include zero, and the stronger reviewer nearly doubles the cost per "
    "episode. This was not what I expected, so I followed every objection through its stored "
    "episode to see where the detected errors went.",
)
p(
    "About half of the failures contain no wrong call at all: of the 113 failed episodes "
    "without review, 52 have every call in the answer key, so a reviewer that reads calls "
    "cannot see them. The agent also executes about 40% of the wrong calls the reviewer "
    "objects to. The stronger reviewer objected to 66 wrong calls, and the agent finally "
    "executed the same call in 27 of them, switched to an answer-key call in 25 (20 of those "
    "episodes passed), and made another wrong call in 7. Finally, the same-model reviewer "
    "called 50 of 109 wrong calls sound, where the stronger one missed 15 of 81. Objections "
    "to right calls cost turns but not passes."
)
run_in(
    "Answer",
    "No measurable gain. The runs rule out a gain above roughly 10 points and a loss above "
    "roughly 4, and that is all they rule out. Detection is not the weak link here. The weak "
    "link is that a warning leaves the decision with the same agent that made the mistake, "
    "and that agent, in the sense of [20], is confident.",
)

h2("4.6 Handing the call to a stronger model (Q6)")
run_in(
    "Question",
    "When a flagged call is handed to a stronger model instead, what does that model do?",
)
run_in(
    "Setup",
    "If the agent overrides the warning, the next thing to try is taking the decision away "
    "from it, which is the handoff condition of section 3.3. I test it at fixed states from "
    "run R5: the 28 misreadings the stronger reviewer flagged, and 12 right calls it "
    "flagged. Sonnet 5.5 is the supervisor and takes the next step 3 times per state. I "
    "compare with the agent's own next step at the same misreadings, with nothing added and "
    "with the reviewer's reason.",
)
img(
    "dec4-1-handoff.png",
    "Figure 4. The next step at the weaker agent's misreadings, by who decides. Left: the "
    "agent, nothing added. Middle: the agent, shown the reviewer's reason. Right: the "
    "stronger model takes the step. Shares are of 10 samples per state (agent) or 3 "
    "(supervisor).",
    3.5,
)
run_in(
    "Result",
    "The supervisor makes the flagged wrong call 5% of the time, against 19% for the agent "
    "with feedback and 73% with nothing added. However, it makes the answer-key call only 7% "
    "of the time. In 88% of its steps it holds the call and replies to the customer, usually "
    "with a question. Handed the 12 right calls, it holds 58% of the time and makes the "
    "right call 42%.",
)
run_in(
    "Answer",
    "The stronger model stops the wrong call, but given the decision it mostly declines to "
    "make one. I did not expect this, and it is the result I find most interesting this term. "
    "Perhaps the missing information is with the customer and not in the transcript, in which "
    "case no supervisor who only reads could do better, whether a model or a person. I have "
    "not tested that. The full-episode run that would show whether a pause ends in a passed "
    "task (R9) stopped at 58 of 216 episodes when the API credits ran out, and I do not "
    "report its result.",
)

h("5. Limitations")
p(
    "The kinds of error come from a model annotator, and this is the limitation I am least "
    "comfortable with. Two model annotators agree on agent-or-benchmark 76% of the time on "
    "the weaker agent, with a kappa of 0.17, and I have not hand-labelled a sample yet. The "
    "counts are also small: 19 errors from one agent and 31 from another, in one domain of "
    "one benchmark. No whole-episode comparison has an interval that excludes zero, and "
    "with 22% disagreement between attempts, 72 tasks cannot detect an effect of a few "
    "points."
)

h("6. Plan for the second term")
run_in(
    "Q7, a review loop",
    "So far the reviewer speaks once. In the loop version the agent proposes again each "
    "time the reviewer objects, up to a fixed number of rounds. Following Prof. Cohen's "
    "comment on December 4, what matters is where the loop stops and not whether a right "
    "call appeared along the way. I will report the share of loops that stop on an answer- "
    "key call, on a wrong call, or never converge, and the rounds used. Per round the "
    "stronger reviewer accepts 3 of 31 misreadings, so I expect its loop to stop on a wrong "
    "call roughly one time in ten.",
)
run_in(
    "Q8, cost against the strong model alone",
    "A weak agent with a strong reviewer is only worth building if it beats the strong model "
    "doing the whole task on cost, on pass rate, or on both. I will add Sonnet 5.5 as the "
    "agent on the same tasks and report tokens, dollars and pass rate per episode for five "
    "conditions, of which Table 4 has the first three.",
)
run_in(
    "Q9, the human condition",
    "I built a page on which a person rules on 40 flagged calls from run R5 (28 misreadings "
    "and 12 right calls) without seeing which is which, and each ruling is timed. I will "
    "rule on it first.",
)
p(
    "After these I will finish the handoff condition in full episodes (R9), hand-label a "
    "sample of the audit, and vary the temperature of the samples, as Prof. Cohen suggested. "
    "The plot I am working towards is one risk-coverage curve [24, 25] for the three "
    "conditions."
)

REFERENCES = [
    "Yao, Shinn, Razavi, Narasimhan. tau-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains. arXiv:2406.12045, 2024.",
    "Barres, Dong, Ray, Si, Narasimhan. tau2-Bench: Evaluating Conversational Agents in a Dual-Control Environment. arXiv:2506.07982, 2025.",
    "Wang, Wei, Schuurmans, Le, Chi, Narang, Chowdhery, Zhou. Self-Consistency Improves Chain of Thought Reasoning in Language Models. ICLR 2023. arXiv:2203.11171.",
    "Kuhn, Gal, Farquhar. Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation. ICLR 2023. arXiv:2302.09664.",
    "Farquhar, Kossen, Kuhn, Gal. Detecting hallucinations in large language models using semantic entropy. Nature 630:625-630, 2024.",
    "Manakul, Liusie, Gales. SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models. EMNLP 2023. arXiv:2303.08896.",
    "Xiong, Hu, Lu, Li, Fu, He, Hooi. Can LLMs Express Their Uncertainty? An Empirical Evaluation of Confidence Elicitation in LLMs. ICLR 2024. arXiv:2306.13063.",
    "Guo, Pleiss, Sun, Weinberger. On Calibration of Modern Neural Networks. ICML 2017. arXiv:1706.04599.",
    "Tan et al. Too Consistent to Detect: A Study of Self-Consistent Errors in LLMs. EMNLP 2025. arXiv:2505.17656.",
    "Ye, Aichberger, Kirchhof, Williamson, Zappella, Gal, Blaas, Golinski. Uncertainty Quantification for LLM Function-Calling. TMLR 2026. arXiv:2604.22985.",
    "Oh et al. Uncertainty Quantification in LLM Agents: Foundations, Emerging Challenges, and Opportunities. ACL 2026. arXiv:2602.05073.",
    "Tayebati, Kumar, Darabi, Ettori, Krishnan, Trivedi. TRACER: Trajectory Risk Aggregation for Critical Episodes in Agentic Reasoning. arXiv:2602.11409, 2026.",
    "Huang, Chen, Mishra, Zheng, Yu, Song, Zhou. Large Language Models Cannot Self-Correct Reasoning Yet. ICLR 2024. arXiv:2310.01798.",
    "Stechly, Valmeekam, Kambhampati. On the Self-Verification Limitations of Large Language Models on Reasoning and Planning Tasks. arXiv:2402.08115, 2024.",
    "Kamoi, Zhang, Zhang, Han, Zhang. When Can LLMs Actually Correct Their Own Mistakes? A Critical Survey of Self-Correction of LLMs. TACL 12, 2024. arXiv:2406.01297.",
    "Goel et al. Great Models Think Alike and this Undermines AI Oversight. arXiv:2502.04313, 2025.",
    "Kang, Yu, Hwang. PolicyGuard: A Dialogue-Grounded Sub-Agent Verifier for Policy Adherence in LLM Agents. arXiv:2606.29225, 2026.",
    "Ta, Zhu, Shayandeh. Reinforced Agent: Inference-Time Feedback for Tool-Calling Agents. GEM Workshop at ACL 2026.",
    "Cuadron, Yu, Liu, Gupta. SABER: Small Actions, Big Errors. Safeguarding Mutating Steps in LLM Agents. arXiv:2512.07850, 2025.",
    "Jiang, Zhang, Wang, Andrews, Khashabi. Feedback Friction: LLMs Struggle to Fully Incorporate External Feedback. arXiv:2506.11930, 2025.",
    "Tyen, Mansoor, Carbune, Chen, Mak. LLMs cannot find reasoning errors, but can correct them given the error location. Findings of ACL 2024. arXiv:2311.08516.",
    "Greenblatt, Shlegeris, Sachan, Roger. AI Control: Improving Safety Despite Intentional Subversion. arXiv:2312.06942, 2023.",
    "Bhatt et al. Ctrl-Z: Controlling AI Agents via Resampling. arXiv:2504.10374, 2025.",
    "El-Yaniv, Wiener. On the Foundations of Noise-free Selective Classification. JMLR 11:1605-1641, 2010.",
    "Geifman, El-Yaniv. Selective Classification for Deep Neural Networks. arXiv:1705.08500, 2017.",
    "Madras, Pitassi, Zemel. Predict Responsibly: Improving Fairness and Accuracy by Learning to Defer. NeurIPS 2018. arXiv:1711.06664.",
    "Mozannar, Sontag. Consistent Estimators for Learning to Defer to an Expert. ICML 2020. arXiv:2006.01862.",
    "Ren et al. Robots That Ask For Help: Uncertainty Alignment for Large Language Model Planners. CoRL 2023. arXiv:2307.01928.",
    "Trinh, Elfeki, et al. HiL-Bench (Human-in-Loop Benchmark): Do Agents Know When to Ask for Help? arXiv:2604.09408, 2026.",
    "Chen, Liu, Yu. When Should Service Agents Reconsider? Difficulty-Routed Control in Customer-Service Operations. arXiv:2607.01426, 2026.",
    "Seshadri, Cahyawijaya, Odumakinde, Singh, Goldfarb-Tarrant. Lost in Simulation: LLM-Simulated Users are Unreliable Proxies for Human Users in Agentic Evaluations. arXiv:2601.17087, 2026.",
    "Zhou et al. Mind the Sim2Real Gap in User Simulation for Agentic Tasks. arXiv:2603.11245, 2026.",
    "Miller. Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations. arXiv:2411.00640, 2024.",
    "Kim et al. Towards a Science of Scaling Agent Systems. arXiv:2512.08296, 2025.",
    "Anthropic. Patterns and problems in emerging multiagent systems. August 2026. anthropic.com/research/multiagent-systems",
    "Shi, Zytek, Razavi, Narasimhan, Barres. tau-Knowledge: Evaluating Conversational Agents over Unstructured Knowledge. arXiv:2603.04370, 2026.",
    "Bansal et al. Does the Whole Exceed its Parts? The Effect of AI Explanations on Complementary Team Performance. CHI 2021. arXiv:2006.14779.",
    "Chen, Zaharia, Zou. FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance. arXiv:2305.05176, 2023.",
    "Aggarwal, Madaan, et al. AutoMix: Automatically Mixing Language Models. NeurIPS 2024. arXiv:2310.12963.",
]

CITATION = re.compile(r"\[(\d+(?:, \d+)*)\]")
runs = [run for para in doc.paragraphs for run in para.runs]
runs += [
    run
    for t in doc.tables
    for row in t.rows
    for cell in row.cells
    for para in cell.paragraphs
    for run in para.runs
]
order: list[int] = []
for para in doc.element.body.iter(qn("w:p")):  # document order, tables included
    for found in CITATION.finditer("".join(node.text or "" for node in para.iter(qn("w:t")))):
        for number in map(int, found.group(1).split(", ")):
            if number not in order:
                order.append(number)
for run in runs:
    if not CITATION.search(run.text):
        continue  # leave runs that hold a picture untouched
    run.text = CITATION.sub(
        lambda m: (
            "[" + ", ".join(str(order.index(int(n)) + 1) for n in m.group(1).split(", ")) + "]"
        ),
        run.text,
    )

doc.add_page_break()
h("References")
for i, number in enumerate(order, 1):
    p(f"[{i}] {REFERENCES[number - 1]}")

out = HERE / "progress-report-draft4.docx"
doc.save(out)
print(f"wrote {out}")
