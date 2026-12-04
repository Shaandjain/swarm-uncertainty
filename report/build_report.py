"""Build the progress report as a .docx: uv run --with python-docx python report/build_report.py

Draft 3, in the voice described in report/STYLE.md, with the structure set after the December 4
meeting: a stated research question, a section that
defines the setting and every count, and one block per experiment (question, setup, result,
answer). The numbers in the text are the printed output of scripts/signals.py,
scripts/subsample.py, scripts/intervene.py, scripts/inepisode.py, scripts/trace.py and
scripts/handoff.py on the archived runs, and are also in meeting/results-dec4.xlsx. Figures come
from meeting/nov27_figures.py. Numbers quoted from other papers were read through a fetch tool
and are listed in report/TO_CHECK.md until checked against the PDFs.
Writes report/progress-report-draft3.docx.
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
p("MIE498 progress report, draft 3. Shaan Jain. Supervisor: Prof. Eldan Cohen. December 2026.")

h("Summary")
p(
    "My question is whether the actions a tool-calling agent is about to get wrong can be "
    "detected before they execute, and who should make the next decision once one is flagged. "
    "I study a single customer-service agent on the retail tasks of tau2-bench [2], and this "
    "term I ran six experiments, each of which is written up in section 4 as a question, a "
    "setup, a result and an answer."
)
p(
    "I started the term expecting that the hard part would be measuring uncertainty well, and "
    "that once an error was detected the rest would follow. The data says roughly the "
    "opposite. Disagreement between ten samples of the agent's next action (the "
    "self-consistency measure we agreed on) identifies wrong actions only weakly, with an "
    "AUROC of 0.61 and 0.60 on two agents, and it misses the errors where the agent misreads "
    "the request or the policy, since the agent misreads the same way in every sample. A "
    "second model that reads the proposed call catches most of those, 28 of 31 on the weaker "
    "agent against 10 of 31 for sampling. So detection turned out to be the easier half."
)
p(
    "What did not follow is the fix. When the reviewer's concern is returned to the agent "
    "inside full episodes, the pass rate moves by +0.032 with a 95% interval from -0.037 to "
    "+0.102, and part of the reason is that the agent goes on to execute about 40% of the "
    "wrong calls it was warned about. When I hand the flagged call to a stronger model "
    "instead, the wrong call mostly disappears, but that model makes the right call only 7% "
    "of the time and otherwise stops to ask the customer. No whole-episode comparison so far "
    "has an interval that excludes zero, and I want to be upfront about that."
)

h("1. Problem and research question")
p(
    "During my internship as a forward-deployed engineer, most of the blockers I saw on agent "
    "deployments were not about what the model could do. As the work handed to an agent gets "
    'more abstract (what used to be "do this narrow task" is now "own this workstream"), '
    "the question that actually decides whether a team trusts it is when the agent should "
    "stop and involve someone else. An agent that never asks makes expensive mistakes, and an "
    "agent that always asks saves nobody any work. The useful one hands over the decisions it "
    "is likely to get wrong and keeps the rest."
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
    "My proposal asked how swarms of agents model uncertainty, under three conditions: a swarm "
    "running alone, a swarm that can escalate to a stronger model, and a swarm that can "
    "escalate to a human. Three things have changed since then."
)
p(
    "The first is that I now study one agent rather than a swarm. On October 9 Prof. Cohen "
    "pointed out that a multi-agent setting and human intervention together confound what is "
    "being measured, because the uncertainty could be each agent's own or it could be about "
    "what the other agents are doing. A controlled study of 260 agent configurations also "
    "finds that coordination hurts on sequential, tool-heavy tasks [34], which is what a "
    "retail conversation is. The second is that I use one definition of uncertainty, "
    "self-consistency over the agent's own next action (section 3.2). The reviewer in section "
    "4.3 is not a second definition of uncertainty. It is a different error signal that I "
    "compare against the first. The third is that the memory thread is dropped, and "
    "hypotheses H1 (swarms beat single agents) and H4 (memory) go with it."
)
p(
    "The three conditions survive, now for one agent: the agent alone, escalation to a "
    "stronger model, and escalation to a human. The first is measured, the second is partly "
    "measured, and the third is built but has not been run."
)

h("2. Related work")
p(
    "Self-consistency was introduced as a way to improve accuracy by voting over sampled "
    "reasoning paths [3], and it has since become a standard black-box confidence signal [7]. "
    "Semantic entropy extends it to free text by grouping answers that mean the same thing "
    "[4, 5], and SelfCheckGPT applies the same idea to hallucination detection [6]. All of "
    "these rest on one premise, which [6] states outright: what a model knows it reproduces "
    "consistently, and what it invents diverges. Tan et al. name the exception. They call it "
    "a self-consistent error, and they show on question answering that these errors do not "
    "shrink as models grow and that every detection method they test struggles with them [9]. "
    "My answer to Q2 is that same failure, in a multi-turn tool-calling agent, with a count "
    "of how often it happens."
)
p(
    "The published numbers on agents look like mine. Ye et al. evaluate uncertainty for "
    "function calling by clustering sampled calls, which is what I do, though on a "
    "single-step benchmark [10]. On tau2-bench retail itself, Oh et al. report AUROCs of 0.58 "
    "to 0.60 for likelihood, entropy and verbalised confidence and describe the results as "
    "close to random [11], and the TRACER paper reports 0.53 to 0.62 for semantic entropy "
    "[12]. Oh et al. did not run a sampling-based estimator because of its cost. I did, and "
    "it lands in the same range."
)
p(
    "On whether one model can check another, the literature is fairly consistent that a "
    "checker helps when it is sounder than the thing it checks. Models are poor at correcting "
    "their own reasoning without outside feedback [13, 14], a survey of the area concludes "
    "that self-correction works when the feedback is reliable and external [15], and judges "
    "share blind spots with models similar to them [16]. Two 2026 papers put a second-model "
    "reviewer in front of tool calls on tau2-bench [17, 18], so the design itself is not new. "
    "SABER shows that state-changing calls are where episodes are decided [19], which is why "
    "I review only those. PolicyGuard's own retail result is nearly flat, 0.596 to 0.605 on "
    "its strictest metric [17]."
)
p(
    "Detecting an error and getting the model to act on it are separate problems. Jiang et "
    "al. show that models resist correct, targeted feedback on question answering, most of "
    "all when they were confident [20], which runs against an older result that correction is "
    "easy once the error is located [21]. The AI control literature takes a different route "
    "altogether. When a monitor flags an action, the protocol does not advise the agent. It "
    "defers to a trusted model, resamples, or audits with scarce human labour [22, 23]."
)
p(
    "Deferral has a theory, though it was built for a simpler problem. Selective "
    "classification trades coverage (the share of cases a model handles itself) against the "
    "error on those cases [24, 25]. Learning to defer adds that the value of handing off "
    "depends on who receives the case [26, 27]. Ren et al. use this to make a robot ask for "
    "help only when it needs to [28], and model cascades send hard queries to a costlier "
    "model to save money [38, 39]. All of these assume one prediction with one label, whereas "
    "an episode here has several irreversible steps and a third option that is neither "
    "acting nor deferring, which is asking the customer. A recent benchmark measures whether "
    "agents ask for help at the right time in coding and SQL [29], and the nearest work on "
    "tau2-bench escalates to a heavier workflow rather than to another decision-maker [30]."
)
p(
    "The benchmark is also noisier than its headline numbers suggest. Its authors measured "
    "their own user simulator and found errors in 40% of retail conversations, 12% of them "
    "critical [2]. Two human studies find that the simulated user shifts agent success by up "
    "to 9 points depending on which model plays it [31], and that simulators are more "
    "cooperative than people [32]. A corrected task set fixes 28 retail answer keys [19]. "
    "This is why I separate the agent's errors from the benchmark's, and why every pass-rate "
    "difference in this report comes with an interval [33]."
)
p(
    "In the papers I opened I did not find a measurement of how often a tool-calling agent "
    "executes a call its reviewer objected to, a comparison of a same-model and a "
    "stronger-model reviewer on this benchmark, or a description of what a stronger model "
    "does with a decision handed to it. I have looked, but I would not claim these do not "
    "exist."
)

h("3. Setting and definitions")
h2("3.1 The task")
p(
    "I use the retail domain of tau2-bench (package tau2, data version 1.0.1). In each task a "
    "simulated customer, played by GPT-4.1 following written instructions the agent cannot "
    "see, contacts an online store to cancel, modify, return or exchange an order. The agent "
    "has the store's written policy and a set of tools. Some tools read the database (look up "
    "a user, an order, a product) and others write to it (cancel an order, exchange items, "
    "change an address). An episode is one full conversation, and it passes when the final "
    "database equals the task's goal state. Each task also comes with an answer key, which "
    "is the list of write calls, with exact arguments, that a correct agent makes."
)
p(
    "I run two agents. Claude Haiku 5.5 passes 90% of episodes on the training tasks, which "
    "is good for a deployment and bad for a study of errors, since it leaves very few to look "
    "at. So I added GPT-4.1 mini, which is weaker (67%) and gives more. Table 1 lists the "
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
            "Sample",
            "One fresh draw of the agent's next step from the same conversation state. I draw N = 10 at each decision point.",
        ),
        (
            "Agreement",
            "The largest number of samples that make the same call (the same tool with the same arguments), divided by N. If 7 of 10 samples make the same call, agreement is 0.7.",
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
            "A second model that reads the policy, the conversation and the proposed call, and answers sound, unsure or wrong with a reason. It never sees the answer key. Anything other than sound is a flag.",
        ),
        ("False alarm", "A flag on an action that is right."),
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
    "second, review with feedback, the reviewer reads each write call before it executes, and "
    "if it flags the call its reason is added to the agent's instructions and the agent's "
    "next step is drawn again. That step is executed whatever it is, so the agent keeps the "
    "decision. The reviewer speaks once per call, meaning that this is a single round of "
    "feedback and not a loop."
)
p(
    "In the third condition, handoff, a flagged call goes to a supervisor that takes the step "
    "itself. It can approve the call, replace it with another, or hold it and reply to the "
    "customer instead, and the agent does not keep the decision. I allow at most three "
    "handoffs per episode. The supervisor in this report is a stronger model. The human "
    "version of the same condition is built and has not been run."
)
h2("3.4 Testing an intervention")
p(
    "The obvious way to test an intervention is to run full episodes with and without it and "
    "compare pass rates. The problem is that whole episodes are noisy: two attempts at the "
    "same task under the same condition disagree on pass or fail 22% of the time, so a small "
    "effect disappears. Thus I test in two stages. First, at a fixed state, I rebuild the "
    "conversation up to the moment before a labelled action, apply the intervention, and "
    "draw the next step 10 times. I compare this with 10 fresh draws from the same state "
    "with nothing added (the control). Each next step is scored against the answer key as "
    "the right call, a pause (the agent asks the customer or looks something up), the same "
    "wrong call, or another call. Second, in full episodes, I compare pass rates on the same "
    "tasks and attempts and compute a 95% interval by resampling tasks 5,000 times [33]."
)
p(
    "In both stages a call is correct only if it matches the answer key, which neither the "
    "agent nor the reviewer ever sees. I never count a call as fixed because a model says it "
    "is."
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
    "samples from the same agent cannot help, so the check has to come from a reader that "
    "starts from the policy and the conversation rather than from the agent's own reasoning. "
    "A reviewer (section 3.2) does this. I fixed its prompt before reading any of its "
    "answers and did not tune it afterwards. I run it twice, once with the same model as the "
    "agent and once with a stronger model, Sonnet 5.5, so that the value of a second look "
    "can be told apart from the value of a better reader.",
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
    "Both reviewers catch every wrong identifier. On misreadings the stronger reviewer "
    "catches 6 of 7 and 28 of 31, the same-model reviewer 2 of 7 and 22 of 31, and sampling 0 "
    "of 7 and 10 of 31. On the weaker agent both reviewers flag more right actions than "
    "sampling does.",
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
    "Both intervals include zero, and the stronger reviewer nearly doubles the cost per "
    "episode. Given that the same reviewer catches 28 of 31 misreadings offline, this was "
    "not what I expected, so I followed every objection through its stored episode to see "
    "where the detected errors went. Three things account for most of the gap.",
)
p(
    "About half of the failures contain no wrong call at all. Of the 113 failed episodes "
    "without review, 52 have every call in the answer key, so they fail for some other "
    "reason (an action the agent never took, for instance) and a reviewer that reads calls "
    "cannot see them."
)
p(
    "The agent also executes about 40% of the wrong calls the reviewer objects to. The "
    "stronger reviewer objected to 66 wrong calls. The agent usually paused first, and once "
    "the pause was over it executed the same call in 27 of the 66, switched to an answer-key "
    "call in 25 (20 of those episodes passed), and made another wrong call in 7. With the "
    "same-model reviewer the split is 23, 21 and 9 of 59."
)
p(
    "Finally, the same-model reviewer called 50 of 109 wrong calls sound, where the stronger "
    "one missed 15 of 81. Objections to right calls, on the other hand, cost turns but not "
    "passes, since the agent made the right call anyway in 70 of 81 and 26 of 32 cases."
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
    "Figure 5. The next step at the weaker agent's misreadings, by who decides. Left: the "
    "agent, nothing added. Middle: the agent, shown the reviewer's reason. Right: the "
    "stronger model takes the step. Shares are of 10 samples per state (agent) or 3 "
    "(supervisor).",
    5.2,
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
    "make one. I did not expect this, and of everything this term it is the result I find "
    "most interesting. Perhaps the missing information is with the customer and not in the "
    "transcript, in which case no supervisor who only reads could do better, whether a model "
    "or a person. I have not tested that. A fixed state also cannot show whether a pause "
    "ends in a passed task. The full-episode run that would show it (R9) stopped at 58 of "
    "216 episodes when the API credits ran out, and I do not report its result.",
)

h("5. Limitations")
p(
    "The kinds of error come from a model annotator, and this is the limitation I am least "
    "comfortable with. Two model annotators agree on agent-or-benchmark 76% of the time on "
    "the weaker agent, with a kappa of 0.17, and I have not hand-labelled a sample yet. If "
    "the split between wrong identifiers and misreadings is off, sections 4.2 to 4.4 move "
    "with it."
)
p(
    "The counts are also small. The findings rest on 19 errors from one agent and 31 from "
    "another, in one domain of one benchmark whose simulated customer is known to err "
    "[2, 31, 32]. No whole-episode comparison has an interval that excludes zero, and with "
    "22% disagreement between attempts, 72 tasks cannot detect an effect of a few points."
)
p(
    "The mechanisms themselves are not new. Self-consistent errors [9], shared blind spots "
    "[16] and resistance to feedback [20] are all established. What I add is their "
    "measurement in a tool-calling agent, the breakdown by kind of error, and the rate at "
    "which the agent overrides its reviewer. Lastly, the numbers I quote from other papers "
    "were read from summaries and still need to be checked against the papers themselves."
)

h("6. Plan for the second term")
p(
    "The second term tests the two escalation conditions properly. Three experiments come "
    "first, and the first two follow directly from Prof. Cohen's comments on December 4."
)
run_in(
    "Q7, a review loop",
    "So far the reviewer speaks once. In the loop version the agent proposes a call, the "
    "reviewer reads it, and if it objects the agent proposes again, up to a fixed number of "
    "rounds. The loop stops when the reviewer answers sound, when the agent pauses to ask "
    "the customer, or at the limit. What matters is where the loop stops and not whether a "
    "right call appeared somewhere along the way, because a reviewer that rejects a right "
    "call or accepts a wrong one makes the loop stop in the wrong place and the agent would "
    "have no way of knowing. For the same-model and the stronger reviewer I will report the "
    "share of loops that stop on an answer-key call, the share that stop on a wrong call, "
    "the share that never converge, and the rounds used, all scored against the answer key. "
    "The single-round data already puts bounds on this. Per round, the stronger reviewer "
    "accepts 3 of 31 misreadings and rejects 18% of right calls, and the same-model reviewer "
    "accepts 9 of 31 and rejects 28%. So I expect the loop with the stronger reviewer to "
    "stop on a wrong call roughly one time in ten, and I expect most loops at a misreading "
    "to end in a pause rather than in a call.",
)
run_in(
    "Q8, cost against the strong model alone",
    "A weak agent with a strong reviewer is only worth building if it beats the strong model "
    "doing the whole task on cost, on pass rate, or on both. I will add Sonnet 5.5 as the "
    "agent on the same tasks and report tokens, dollars and pass rate per episode, and "
    "dollars per passed episode, for five conditions: the weak agent alone, with a "
    "same-model reviewer, with a strong reviewer, with handoff to the strong model, and the "
    "strong model alone. Table 5 has the first three.",
)
run_in(
    "Q9, the human condition",
    "I built a page on which a person rules on 40 flagged calls from run R5 (28 misreadings "
    "and 12 right calls) without seeing which is which, and each ruling is timed. I will "
    "rule on it first. People who approve an AI's suggestions tend to over-accept them [37], "
    "so I will not treat the human as an oracle.",
)
p(
    "After these I will finish the handoff condition in full episodes (R9) and compare it on "
    "matched tasks, hand-label a sample of the audit and re-score against the corrected "
    "answer keys [19], and classify the failures that contain no wrong call. I will also "
    "test how the temperature of the samples changes agreement at the misreadings, as Prof. "
    "Cohen suggested. The plot I am working towards is a single risk-coverage curve [24, 25] "
    "with the error rate on the calls the agent keeps against the share it hands off, for "
    "each of the three conditions."
)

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

out = HERE / "progress-report-draft3.docx"
doc.save(out)
print(f"wrote {out}")
