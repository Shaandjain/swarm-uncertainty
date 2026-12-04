"""Build the progress report as a .docx: uv run --with python-docx python report/build_report.py

Draft 2, restructured after the December 4 meeting: a stated research question, a section that
defines the setting and every count, and one block per experiment (question, setup, result,
answer). The numbers in the text are the printed output of scripts/signals.py,
scripts/subsample.py, scripts/intervene.py, scripts/inepisode.py, scripts/trace.py and
scripts/handoff.py on the archived runs, and are also in meeting/results-dec4.xlsx. Figures come
from meeting/nov27_figures.py. Numbers quoted from other papers were read through a fetch tool
and are listed in report/TO_CHECK.md until checked against the PDFs.
Writes report/progress-report-draft2.docx.
"""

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


def img(name: str, caption: str, width: float = 6.0) -> None:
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
p("MIE498 progress report, draft 2. Shaan Jain. Supervisor: Prof. Eldan Cohen. December 2026.")

h("Summary")
p(
    "This thesis asks whether a tool-calling agent's wrong actions can be detected before they "
    "execute, and who should make the next decision once one is flagged. I study one "
    "customer-service agent on the retail tasks of tau2-bench [2]. This term I ran six "
    "experiments. Each is reported in section 4 as a question, a setup, a result and an answer."
)
p(
    "The answers so far are these. Disagreement between ten samples of the agent's next action "
    "identifies its wrong actions only weakly (AUROC 0.61 and 0.60 on two agents). It misses "
    "the errors in which the agent misreads the request or the policy, because the agent "
    "misreads the same way in every sample. A second model that reviews the proposed call "
    "catches most of these: 28 of 31 on the weaker agent, against 10 of 31 for sampling. "
    "Returning the reviewer's concern to the agent does not measurably raise the task pass "
    "rate (+0.032, 95% interval -0.037 to +0.102), in part because the agent goes on to execute "
    "about 40% of the wrong calls the reviewer objects to. Handing the flagged call to a "
    "stronger model stops the wrong call, but that model makes the right call only 7% of the "
    "time and otherwise pauses to ask the customer. No comparison of whole episodes has yet "
    "shown a gain that excludes zero."
)

h("1. Problem and research question")
p(
    "Agents are being given whole workstreams, and the practical blocker is often knowing when "
    "the agent should stop and involve someone else. An agent that never asks makes costly "
    "mistakes. An agent that always asks saves no work. The useful agent hands over the "
    "decisions it is likely to get wrong and keeps the rest."
)
run_in(
    "Research question",
    "For a tool-calling agent, can the actions it is about to get wrong be detected before "
    "they execute, and once an action is flagged, who should make the next decision: the agent "
    "itself, a stronger model, or a human?",
)
p("I break this into six questions that I answered this term and three that remain.")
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
h2("How the scope changed from the proposal")
p(
    "The proposal asked how swarms of agents model uncertainty, with three conditions: a swarm "
    "alone, a swarm that escalates to a stronger model, and a swarm that escalates to a human. "
    "Three things changed."
)
b(
    "One agent, not a swarm. On October 9 Prof. Cohen pointed out that a multi-agent setting "
    "and human intervention together confound what is being measured. I fixed the setting to a "
    "single agent. A controlled study of 260 agent configurations also finds coordination "
    "hurts on sequential, tool-heavy tasks [34], which a retail conversation is."
)
b(
    "One definition of uncertainty: self-consistency over the agent's own next action, defined "
    "in section 3. The reviewer in section 4.3 is not a second definition of uncertainty. It is "
    "a different error signal that I compare against it."
)
b("The memory thread is dropped, with hypotheses H1 (swarms beat single agents) and H4 (memory).")
p(
    "The three conditions survive, now for one agent: the agent alone, escalation to a stronger "
    "model, and escalation to a human. The first is measured, the second is partly measured, "
    "and the third is built but not run."
)

h("2. Related work")
p(
    "Agreement between samples assumes errors scatter. Self-consistency was introduced to "
    "improve accuracy by voting over sampled reasoning paths [3] and became a standard "
    "black-box confidence signal [7]. Semantic entropy generalises it to free text [4, 5], and "
    "SelfCheckGPT applies it to hallucination detection [6]. All rest on one premise, stated in "
    "[6]: what a model knows it reproduces consistently, and what it invents diverges. Tan et "
    "al. name the exception, self-consistent errors, and show on question answering that they "
    "do not shrink as models grow and that every detection method they test struggles with "
    "them [9]. My answer to Q2 is that failure mode in a multi-turn tool-calling agent, with a "
    "count of how often it occurs."
)
p(
    "On agents the published numbers look like mine. Ye et al. evaluate uncertainty for "
    "function calling by clustering sampled calls, as I do, on a single-step benchmark [10]. "
    "On tau2-bench retail, Oh et al. report AUROCs of 0.58 to 0.60 for likelihood, entropy and "
    "verbalised confidence and call the results close to random [11], and the TRACER paper "
    "reports 0.53 to 0.62 for semantic entropy [12]. Oh et al. did not run a sampling-based "
    "estimator because of its cost. I did, and it lands in the same range."
)
p(
    "A checker helps when it is sounder than the thing it checks. Models are poor at correcting "
    "their own reasoning without outside feedback [13, 14], and a survey concludes "
    "self-correction works when the feedback is reliable and external [15]. Judges share blind "
    "spots with similar models [16]. Two 2026 papers put a second-model reviewer in front of "
    "tool calls on tau2-bench [17, 18], and SABER shows that state-changing calls are where "
    "episodes are decided [19], which is why I review only those. PolicyGuard's retail result "
    "is nearly flat, 0.596 to 0.605 on its strictest metric [17]."
)
p(
    "Feedback is not uptake. Jiang et al. show that models resist correct, targeted feedback on "
    "question answering, most of all when they were confident [20], against an older result "
    "that correction is easy once the error is located [21]. The AI control literature offers "
    "an alternative to advising the agent: when a monitor flags an action, the protocol defers "
    "to a trusted model, resamples, or audits with scarce human labour [22, 23]."
)
p(
    "Deferral has a theory built for a simpler problem. Selective classification trades "
    "coverage, the share of cases a model handles itself, against the error on those cases "
    "[24, 25]. Learning to defer adds that the value of handing off depends on who receives the "
    "case [26, 27]. Ren et al. use this to make a robot ask for help only when needed [28], and "
    "model cascades send hard queries to a costlier model to save cost [38, 39]. These "
    "frameworks assume one prediction with one label. An episode here has several irreversible "
    "steps and a third option that is neither acting nor deferring, which is asking the "
    "customer. A new benchmark measures whether agents ask for help at the right time in coding "
    "and SQL [29], and the nearest work on tau2-bench escalates to a heavier workflow, not to "
    "another decision-maker [30]."
)
p(
    "The benchmark is noisy. Its authors measured their own user simulator and found errors in "
    "40% of retail conversations, 12% of them critical [2]. Two human studies find that the "
    "simulated user shifts agent success by up to 9 points depending on the model that plays "
    "it [31] and that simulators are more cooperative than people [32]. A corrected task set "
    "fixes 28 retail answer keys [19]. This is why I separate the agent's errors from the "
    "benchmark's, and why I report intervals on every pass-rate difference [33]."
)
p(
    "I did not find, in the papers I opened, a measurement of how often a tool-calling agent "
    "executes a call its reviewer objected to, a same-model against stronger-model reviewer on "
    "this benchmark, or what a stronger model does with a decision handed to it."
)

h("3. Setting and definitions")
h2("3.1 The task")
p(
    "I use the retail domain of tau2-bench (package tau2, data version 1.0.1). In each task a "
    "simulated customer, played by GPT-4.1 following hidden written instructions, contacts an "
    "online store to cancel, modify, return or exchange an order. The agent has the store's "
    "written policy and a set of tools. Some tools read the database (look up a user, an order, "
    "a product). Others write to it (cancel an order, exchange items, change an address). An "
    "episode is one full conversation. It passes when the final database equals the task's "
    "goal state. Each task also has an answer key: the list of write calls, with exact "
    "arguments, that a correct agent makes."
)
p(
    "I run two agents. Claude Haiku 5.5 passes 90% of episodes on the training tasks, which "
    "leaves few errors to study. GPT-4.1 mini is weaker (67%) and gives more. Table 1 lists the "
    "runs. All sampling is at temperature 1.0."
)
table(
    [
        ("Run", "Agent", "Tasks x attempts", "Episodes", "Used for"),
        ("R1", "Haiku 5.5, 10 samples", "72 training x 2", "144", "Q1 to Q4"),
        ("R2", "Haiku 5.5, 10 samples", "39 held-out x 2", "78", "Q1 to Q4"),
        (
            "R3",
            "Haiku 5.5, 10 samples",
            "28 training tasks chosen for errors x 6",
            "166",
            "Q2 to Q4 (more errors)",
        ),
        ("R5", "GPT-4.1 mini, 10 samples", "72 training x 2", "144", "Q1 to Q4, Q6"),
        ("R6", "GPT-4.1 mini, no review", "72 training x 4", "288", "Q5 baseline"),
        ("R7", "GPT-4.1 mini, reviewed by GPT-4.1 mini", "72 training x 4", "288", "Q5"),
        ("R8", "GPT-4.1 mini, reviewed by Sonnet 5.5", "72 training x 3", "216", "Q5"),
        (
            "R9",
            "GPT-4.1 mini, flagged calls handed to Sonnet 5.5",
            "20 tasks so far",
            "58 of 216",
            "Q6, incomplete",
        ),
    ],
    (0.45, 2.2, 1.85, 0.8, 1.2),
)
p(
    "Table 1. Runs behind this report. R3 uses tasks picked because an earlier run showed an "
    "error or a disagreement on them, so I use it to count kinds of error and never to estimate a rate "
    "over all tasks. R4, a run that tested asking the customer a question, is not used here."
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
            "Sample",
            "One fresh draw of the agent's next step from the same conversation state. I draw N = 10 at each decision point.",
        ),
        (
            "Agreement",
            "The largest number of samples that make the same call, meaning the same tool with the same arguments, divided by N. If 7 of 10 samples make the same call, agreement is 0.7.",
        ),
        ("Uncertainty U", "1 minus agreement. All 10 agree: U = 0. 7 of 10 agree: U = 0.3."),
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
            "A wrong action that a model annotator attributes to the agent and not to the benchmark. Two kinds follow.",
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
            "A second model that reads the policy, the conversation and the proposed call, and answers sound, unsure or wrong with a reason. It never sees the answer key. Anything other than sound is a flag.",
        ),
        ("False alarm", "A flag on an action that is right."),
    ],
    (1.35, 5.15),
)
p(
    'Table 2. Definitions. A count such as "6 of 12" in this report always means: of 12 '
    "actions of the stated kind, the signal flagged 6. It is a count of flagged actions, not a "
    "level of uncertainty."
)
h2("3.3 The three conditions")
b("Agent alone. The agent's call is executed as proposed.")
b(
    "Review with feedback. Before a write call executes, the reviewer reads it. If it flags "
    "the call, its reason is added to the agent's instructions and the agent's next step is "
    "drawn again. That step is executed whatever it is. The agent keeps the decision. The "
    "reviewer speaks once per call, so this is one round of feedback, not a loop."
)
b(
    "Handoff. A flagged call goes to a supervisor, which takes the step itself: it can approve "
    "the call, replace it with another, or hold it and reply to the customer instead. The "
    "agent does not keep the decision. At most three handoffs per episode."
)
p(
    "The supervisor is a stronger model in this report. The human version of the same "
    "condition is built and not yet run."
)
h2("3.4 How I test an intervention")
p(
    "Whole episodes are noisy: two attempts at the same task under the same condition disagree "
    "on pass or fail 22% of the time. So I test in two stages. First, at a fixed state: I "
    "rebuild the conversation up to the moment before a labelled action, apply the "
    "intervention, and draw the next step 10 times. I compare with 10 fresh draws from the "
    "same state with nothing added, the control. Each next step is scored against the answer "
    "key as the right call, a pause (the agent asks the customer or looks something up), the "
    "same wrong call, or another call. Second, in full episodes: I compare pass rates on the "
    "same tasks and attempts, and compute a 95% interval by resampling tasks 5,000 times [33]. "
    "In both stages correctness is always scored against the answer key, which neither the "
    "agent nor the reviewer sees. I never count a call as fixed because a model says it is."
)

h("4. Experiments")
h2("4.1 Does disagreement between samples identify wrong actions? (Q1)")
run_in(
    "Setup",
    "Runs R1, R2 and R5. For every labelled action I compute agreement over 10 samples and "
    "ask how well it separates the agent's own errors from right actions. AUROC is the "
    "probability that a randomly chosen error has lower agreement than a randomly chosen right "
    "action. It needs no threshold. 0.5 is chance.",
)
img(
    "nov27-1-certainty.png",
    "Figure 1. Haiku 5.5, runs R1 and R2. Each bar is the share of decisions at that level of "
    'agreement that were wrong. "6 of 314" means 314 actions had all 10 samples agree and 6 '
    "of those were wrong. The right panel repeats this for the plan the agent proposes to the "
    "customer before acting.",
)
run_in(
    "Result",
    "AUROC is 0.61 (95% interval 0.48 to 0.82) on Haiku 5.5 and 0.60 (0.51 to 0.69) on GPT-4.1 "
    "mini. Lower agreement does go with more errors, but most errors sit where all 10 samples "
    "agree: 6 of Haiku's 8 errors in R1 and R2. Table 3 shows what each threshold flags.",
)
table(
    [
        (
            "Flag when",
            "Haiku: errors flagged",
            "Haiku: right actions flagged",
            "Mini: errors flagged",
            "Mini: right actions flagged",
        ),
        ("Any sample disagrees", "6 of 19", "34 of 613 (6%)", "10 of 31", "13 of 109 (12%)"),
        (
            "7 or fewer of 10 agree (below 80%)",
            "4 of 19",
            "11 of 613 (2%)",
            "4 of 31",
            "9 of 109 (8%)",
        ),
        ("5 or fewer of 10 agree", "1 of 19", "0 of 613", "1 of 31", "2 of 109 (2%)"),
    ]
)
p(
    "Table 3. The agent's own errors and right actions flagged at three thresholds. Haiku: runs "
    "R1 to R3. Mini: run R5. Using fewer samples does not help: on the weaker agent the first "
    "3, 5 and 10 samples flag 5, 8 and 10 of the 31 errors."
)
run_in(
    "Answer",
    "Weakly. Even the most sensitive threshold catches a third of the errors, and an 80% "
    "threshold catches 4 of 19 and 4 of 31. The AUROC matches what others report on this "
    "benchmark with different signals [11, 12].",
)

h2("4.2 Which errors does sampling miss, and why? (Q2)")
run_in(
    "Setup",
    "The same runs plus R3. A model annotator (Sonnet 5.5, with a rubric fixed before I read "
    "any of its labels) classifies each wrong action as a wrong identifier, a misreading, or a "
    "benchmark error. I then count how many errors of each kind sampling flags, using any "
    "disagreement as the flag.",
)
img(
    "dec3-1-kinds.png",
    "Figure 2. Share of actions each signal flags. First three panels: the agent's own errors "
    "by kind. Last two panels: right actions, where a flag is a false alarm. Labels give the "
    'counts, for example "6 of 12": 12 wrong-identifier errors, 6 flagged. Light blue is '
    "sampling. Dark blue and red are the reviewers of section 4.3.",
)
run_in(
    "Result",
    "Haiku made 19 errors of its own: 12 wrong identifiers and 7 misreadings. Sampling flagged "
    "6 of the 12 wrong identifiers and 0 of the 7 misreadings. All 31 of the weaker agent's "
    "errors were misreadings, and sampling flagged 10.",
)
run_in(
    "Answer",
    "Sampling misses misreadings. A wrong identifier is a slip, so fresh samples often pick a "
    "different value and the disagreement shows. A misreading is a belief about what the "
    "customer wants or what the policy allows, so every sample acts on the same belief and the "
    "agent looks certain. This is the self-consistent error of [9], here in an agent.",
)

h2("4.3 Does a second model catch them, and must it be stronger? (Q3)")
run_in(
    "Setup",
    "The same labelled actions. A reviewer reads the policy, the conversation and the proposed "
    "call (section 3.2). I fixed its prompt before reading any answers and did not tune it. I "
    "run it twice: with the same model as the agent, and with a stronger model, Sonnet 5.5. "
    "The same-model reviewer measures the value of a second look. The stronger one adds the "
    "value of a better reader.",
)
table(
    [
        (
            "Signal",
            "Haiku: wrong identifiers",
            "Haiku: misreadings",
            "Mini: misreadings",
            "Haiku: false alarms",
            "Mini: false alarms",
        ),
        ("Samples disagree", "6 of 12", "0 of 7", "10 of 31", "34 of 612 (6%)", "13 of 109 (12%)"),
        (
            "Review, same model",
            "12 of 12",
            "2 of 7",
            "22 of 31",
            "38 of 612 (6%)",
            "31 of 109 (28%)",
        ),
        (
            "Review, Sonnet 5.5",
            "12 of 12",
            "6 of 7",
            "28 of 31",
            "36 of 612 (6%)",
            "20 of 109 (18%)",
        ),
    ]
)
p(
    "Table 4. Errors caught and right actions flagged by each signal. Same data as Figure 2. "
    "One of Haiku's 613 right actions has no review and is left out."
)
run_in(
    "Result",
    "Both reviewers catch every wrong identifier. On misreadings the stronger reviewer catches "
    "6 of 7 and 28 of 31, the same-model reviewer 2 of 7 and 22 of 31, and sampling 0 of 7 and "
    "10 of 31. On the weaker agent the reviewers flag more right actions than sampling does.",
)
run_in(
    "Answer",
    "Yes, a reviewer catches most of what sampling misses. A same-model reviewer already "
    "helps, and a stronger one helps more and raises fewer false alarms. The price is false "
    "alarms on 18% to 28% of the weaker agent's right actions. I have not yet separated "
    "whether the stronger reviewer wins because it is stronger or because it reads the "
    "conversation fresh.",
)

h2("4.4 When the concern is returned, does the agent correct the call? (Q4)")
run_in(
    "Setup",
    "Fixed-state replays (section 3.4) at the agent's own errors. Three interventions, each "
    "compared with a control with nothing added: an instruction to check the call, the "
    "same-model reviewer's reason, and the stronger reviewer's reason. 10 next steps per state.",
)
img(
    "dec3-2-replays.png",
    "Figure 3. The agent's next step at its own errors, as a share of 10 fresh samples per "
    "state. Dark blue: the answer-key call. Light blue: a pause to ask or look up. The "
    "remainder is a wrong call. The number of states under each bar differs because a "
    "reviewer's reason exists only at the states that reviewer flagged.",
)
run_in(
    "Result",
    "At Haiku's 12 wrong identifiers the right call comes 5% of the time with nothing added, "
    "35% when told to check, and 86% when shown the reviewer's reason. At the weaker agent's "
    "misreadings the right call comes 16% of the time with nothing added and 28% when shown "
    "the stronger reviewer's reason (28 states). In that last case the agent pauses 48% of the "
    "time and repeats the same wrong call 19%.",
)
run_in(
    "Answer",
    "It depends on the kind of error. Feedback fixes wrong identifiers. It does not fix "
    "misreadings: it mostly turns a wrong call into a pause.",
)

h2("4.5 Does review inside full episodes raise the pass rate, and at what cost? (Q5)")
run_in(
    "Setup",
    "Runs R6, R7 and R8: the weaker agent on the 72 training tasks with no review, with a "
    "same-model reviewer, and with Sonnet 5.5 as reviewer, under the review-with-feedback "
    "condition of section 3.3. One sample per decision, so the agent is the benchmark's plain "
    "agent plus the reviewer. I compare pass rates on matched tasks and attempts.",
)
table(
    [
        (
            "Condition",
            "Episodes",
            "Pass rate",
            "Change against no review (95% interval)",
            "Interruptions per episode",
            "Cost per episode",
            "Cost per passed episode",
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
    ]
)
p(
    "Table 5. Review inside full episodes. An interruption is a flagged call. Cost is API "
    "spend on the agent, the simulated customer and the reviewer."
)
img(
    "dec3-4-episodes.png",
    "Figure 4. Left: pass rate per condition. Right: change in pass rate against no review on "
    "matched tasks and attempts, with 95% intervals.",
)
run_in(
    "Result",
    "Both intervals include zero. The stronger reviewer nearly doubles the cost per episode. To "
    "see where the detected errors went, I followed every objection through its episode. "
    "Three things account for the gap.",
)
b(
    "About half of the failures contain no wrong call. Of 113 failed episodes without review, "
    "52 have every call in the answer key. They fail for another reason, such as an action the "
    "agent never took, and a reviewer of calls cannot see them."
)
b(
    "The agent executes about 40% of the wrong calls the reviewer objects to. The stronger "
    "reviewer objected to 66 wrong calls. The agent finally executed the same call in 27, "
    "switched to an answer-key call in 25 (20 of those episodes passed), and made another "
    "wrong call in 7. With the same-model reviewer the split is 23, 21 and 9 of 59."
)
b("The same-model reviewer called 50 of 109 wrong calls sound. The stronger one missed 15 of 81.")
p(
    "Objections to right calls cost turns but not passes: the agent made the right call anyway "
    "in 70 of 81 and 26 of 32 cases."
)
run_in(
    "Answer",
    "No measurable gain. The runs rule out a gain above about 10 points and a loss above about "
    "4. Detection is not the weak link. The weak link is that a warning leaves the decision "
    "with the agent that made the mistake.",
)

h2("4.6 When a flagged call is handed to a stronger model, what does it do? (Q6)")
run_in(
    "Setup",
    "The handoff condition of section 3.3, at fixed states from run R5: the 28 misreadings the "
    "stronger reviewer flagged, and 12 right calls it flagged. Sonnet 5.5 is the supervisor "
    "and takes the next step 3 times per state. I compare with the agent's own next step at "
    "the same misreadings, with nothing added and with the reviewer's reason.",
)
img(
    "dec4-1-handoff.png",
    "Figure 5. The next step at the weaker agent's misreadings, by who decides. Left: the "
    "agent, nothing added. Middle: the agent, shown the reviewer's reason. Right: the stronger "
    "model takes the step. Shares are of 10 samples per state (agent) or 3 (supervisor).",
    5.2,
)
run_in(
    "Result",
    "The supervisor makes the flagged wrong call 5% of the time, against 19% for the agent "
    "with feedback and 73% with nothing added. But it makes the answer-key call only 7% of the "
    "time. In 88% of its steps it holds the call and replies to the customer, usually with a "
    "question. Handed the 12 right calls, it holds 58% of the time and makes the right call "
    "42%.",
)
run_in(
    "Answer",
    "It stops the wrong call and mostly does not make the right one. One reading is that the "
    "missing information is with the customer and not in the transcript, so a supervisor who "
    "only reads cannot do better. I have not tested that reading. A fixed state cannot show "
    "whether a pause ends in a passed task. The full-episode run that would show it (R9) "
    "stopped at 58 of 216 episodes when the API credits ran out, and I do not report its "
    "result.",
)

h("5. Limitations")
b(
    "The error kinds come from a model annotator. Two model annotators agree on "
    "agent-or-benchmark 76% of the time on the weaker agent, with kappa 0.17. No sample has "
    "been hand-labelled yet."
)
b(
    "The counts are small: 19 errors from one agent and 31 from another, in one domain of one "
    "benchmark whose simulated customer is known to err [2, 31, 32]."
)
b(
    "No whole-episode comparison has an interval that excludes zero. With 22% disagreement "
    "between attempts, 72 tasks cannot detect an effect of a few points."
)
b(
    "The mechanisms are not new. Self-consistent errors [9], shared blind spots [16] and "
    "feedback resistance [20] are established. What I add is their measurement in a "
    "tool-calling agent, the breakdown by kind of error, and the rate at which the agent "
    "overrides its reviewer."
)
b(
    "Numbers I quote from other papers were read from summaries and still need checking "
    "against the papers."
)

h("6. Plan for the second term")
p(
    "The second term tests the two escalation conditions properly. Three experiments come "
    "first. The first two follow from Prof. Cohen's comments on December 4."
)
run_in(
    "Q7: does a review loop converge on the right call",
    "So far the reviewer speaks once. In the loop version, the agent proposes a call, the "
    "reviewer reads it, and if it objects the agent proposes again, up to a fixed number of "
    "rounds. The loop stops when the reviewer answers sound, when the agent pauses to ask the "
    "customer, or at the limit. What matters is the state at the stop, not whether a right "
    "call appeared along the way: a reviewer that rejects a right call, or accepts a wrong "
    "one, makes the loop stop in the wrong place. I will report, for the same-model and the "
    "stronger reviewer, the share of loops that stop on an answer-key call, the share that "
    "stop on a wrong call, the share that never converge, and the rounds used. Correctness is "
    "scored against the answer key. The single-round data already bound the result. Per "
    "round, the stronger reviewer accepts 3 of 31 misreadings and rejects 18% of right calls, "
    "and the same-model reviewer accepts 9 of 31 and rejects 28%.",
)
run_in(
    "Q8: is the combination cheaper than the strong model alone",
    "A weak agent with a strong reviewer is only worth building if it beats the strong model "
    "doing the whole task on cost, on pass rate, or both. I will add Sonnet 5.5 as the agent "
    "on the same tasks and report tokens, dollars and pass rate per episode, and dollars per "
    "passed episode, for five conditions: the weak agent alone, with a same-model reviewer, "
    "with a strong reviewer, with handoff to the strong model, and the strong model alone. "
    "Table 5 has the first three.",
)
run_in(
    "Q9: the human condition",
    "I built a page on which a person rules on 40 flagged calls from run R5, 28 misreadings "
    "and 12 right calls, without seeing which is which. Each ruling is timed. I will rule on "
    "it first. People who approve an AI's suggestions tend to over-accept them [37], so I will "
    "not treat the human as an oracle.",
)
p("After these:")
b("Finish the handoff condition in full episodes (R9) and compare it on matched tasks.")
b(
    "Report the conditions on one risk-coverage curve [24, 25]: the error rate on the calls "
    "the agent keeps, against the share it hands off."
)
b("Hand-label a sample of the audit and re-score against the corrected answer keys [19].")
b(
    "Test how the temperature of the samples changes agreement at the misreadings, as Prof. "
    "Cohen suggested."
)
b("Classify the failures that contain no wrong call.")

h("References")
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
for i, ref in enumerate(REFERENCES, 1):
    p(f"[{i}] {ref}")

out = HERE / "progress-report-draft2.docx"
doc.save(out)
print(f"wrote {out}")
