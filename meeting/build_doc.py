"""Build the meeting document as a .docx: uv run --with python-docx python meeting/build_doc.py

Google Docs only takes images at upload, so a version with new figures is built here and
uploaded as a new file. Figures come from meeting/nov27_figures.py; run that first. The numbers
in the text are the printed output of scripts/signals.py, scripts/subsample.py,
scripts/intervene.py, scripts/inepisode.py and scripts/pilot.py on the archived runs.
Writes meeting/progress-and-plan-v4.docx.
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


doc.add_heading("MIE498: progress and plan", level=0)
p(
    "Updated December 3. Sections changed or added since the last version are marked (updated) or (new)."
)

h("The plan I set out with")
p(
    "My proposal asked how teams of AI agents model uncertainty on long tasks, and which "
    "interventions turn a good uncertainty estimate into better results. The interventions were "
    "a human the agents can consult and a stronger model they can consult. It set four "
    "hypotheses: that a team outperforms a single agent, that consulting a human helps most on "
    "the most uncertain tasks, that a stronger model gives part of that benefit at lower cost, "
    "and that keeping earlier work within reach preserves performance as tasks get longer."
)

h("Why I started with a single agent")
p(
    "In our October 9 meeting Prof. Cohen pointed out that studying a team and human "
    "intervention together would confound the measurement. With several agents it is unclear "
    "whose uncertainty is being measured, and a change in accuracy could come from the team "
    "structure or from the intervention."
)
p(
    "I therefore fixed one agent and one definition of uncertainty first. In that setting a "
    "change in accuracy can be attributed to the uncertainty signal and the intervention it "
    "triggers, which gives a baseline I can trust before adding agents."
)
p(
    "This makes the question for this term narrower: is there a signal that says when one agent "
    "is about to make a mistake? Every intervention in the proposal depends on having one."
)

h("The first approach: agreement between samples")
p(
    "The task is tau2-bench retail. One agent (Claude Haiku 5.5) serves a simulated customer and "
    "changes a store database under a written policy. I measure uncertainty at two points: the "
    "plan the agent proposes to the customer, and the action that changes the database."
)
p(
    "I defined uncertainty by self-consistency. At a decision state s the agent is sampled "
    "N = 10 times, and n_a(s) is the number of samples that choose action a."
)
img("nov27-eq-uncertainty.png", 3.6)
p(
    "U is 0 when all ten samples agree and grows as they split. The agent hands the decision "
    "off when U reaches a threshold τ."
)
p(
    "I fitted τ instead of choosing it by hand. On the training tasks I took the threshold that "
    "catches the most wrong decisions while calling for help at most B = 0.25 times per episode, "
    "then checked it on held-out tasks."
)
img("nov27-eq-threshold.png", 4.6)
p("The fit gave τ = 0.4 at the plan: hand off when six or fewer of the ten samples agree.")

h("Where it fell short")
img("nov27-1-certainty.png")
p(
    "At the action, 6 of the agent's 8 errors occurred when all ten samples agreed. At the "
    "plan, errors are more common when samples disagree, but the fitted threshold caught 4 of "
    "14 wrong plans on the training tasks and 1 of 6 on the held-out tasks."
)
p(
    "Acting on it did not help either. Asking the customer whenever plan samples disagreed "
    "changed the pass rate by +0.031, with a 95% interval of -0.031 to +0.086."
)

h("Five samples against ten (new)")
img("dec3-3-samples.png")
p(
    "The five-sample runs from October were not kept, so I rebuilt that result from the "
    "ten-sample runs by keeping the first five samples of each decision. The decisions and "
    "their labels are the same, so only the signal changes. On Haiku, five samples flag 1 of "
    "the 8 errors and ten flag 2. On the weaker agent described below, five flag 8 of 31 and "
    "ten flag 10 of 31. More samples do not close the gap. The AUROC at the action with ten "
    "samples is 0.61 on Haiku (95% interval 0.48 to 0.82) and 0.60 on the weaker agent (0.51 "
    "to 0.69)."
)
p(
    "I also reran the plain agent with one sample and no measurement, whose earlier output was "
    "lost. It passes 0.854 of 144 episodes. The ten-sample run, which acts on the majority of "
    "its samples, passes 0.896 on the same tasks. The difference is +0.042 with a 95% interval "
    "of -0.014 to +0.104, so I cannot say that acting on the majority helps."
)

h("Why it fell short")
img("nov27-2-sources.png", 5.2)
p(
    "U measures how much the agent's answer varies between samples. It says nothing about "
    "whether the agent's final answer is right. I audited every action the benchmark marked "
    "wrong, and the agent's errors are mostly of the second kind: it describes the right "
    "product to the customer and then calls with a different item ID. Resampling at that point "
    "repeats the same wrong ID in 88% of samples, so U stays near 0."
)
p(
    "The audit also showed that 42 of the 70 labelled errors come from the benchmark, not the "
    "agent, which weakens any signal scored against the raw labels."
)

h("The shift: review the call instead of resampling it")
img("nov27-0-architecture.png")
p(
    "An error the agent makes consistently needs a signal that looks at the decision from "
    "outside. In the current setup, a reviewer reads the policy, the conversation and the "
    "proposed call, without the answer key, and answers sound, unsure or wrong."
)
img("nov27-3-signals.png")
p(
    "The same model reviewing its own call catches 7 of the 8 errors and flags 1.9% of right "
    "actions. Agreement between action samples catches 2 of 8."
)
img("nov27-4-replay.png", 4.6)
p(
    "I then rebuilt the conversation at each wrong-ID error and sampled the agent's next step "
    "again. With the reviewer's concern shown, 83% of samples make the right call, with no "
    "human involved. When the reviewer flags a right action, the agent pauses to ask or look "
    "something up in 43% of samples and never switches to a wrong action."
)

h("When intervening pays")
img("nov27-eq-rule.png", 3.6)
p(
    "Here q is the chance the intervention fixes the error, and c is the cost of an "
    "intervention as a share of the cost of a wrong action. The first term is the share of a "
    "signal's flags that are real errors: 0.06 for plan disagreement and 0.54 for the "
    "same-model review. With q = 0.83 for wrong-ID errors, review pays while an intervention "
    "costs less than 0.45 of a wrong action. Plan disagreement pays only below 0.06, even if "
    "every intervention worked."
)

h("How this connects back to the proposal")
b(
    "Consulting a stronger model: the review by Sonnet 5.5 is this condition. It caught 8 of 8 "
    "errors, against 7 of 8 for the same model."
)
b(
    "Consulting a human: the human becomes the last step, called only when the agent and the "
    "reviewer still disagree. This is planned, not built."
)
b(
    "Multi-agent: the agent and reviewer are a two-agent structure with fixed roles, which is "
    "the narrow form we discussed on October 9."
)

h("Which signal catches which kind of error (updated)")
img("dec3-1-kinds.png", 6.5)
p(
    "The results above rest on 8 errors. Two things are new. The review of the target run is "
    "now complete, which brings Haiku to 19 of its own errors: 12 wrong item IDs and 7 "
    "misreadings of the request or the policy. The target tasks were chosen because their "
    "samples disagreed, so they favour self-consistency. And the weaker agent, gpt-4.1-mini on "
    "the same 72 training tasks (144 episodes, pass rate 0.674, 41 wrong actions), is now "
    "audited and reviewed by Sonnet 5.5, the same model used for the Haiku runs."
)
b(
    "The weaker agent's errors are a different kind. The audit finds 31 misreadings, no wrong "
    "item IDs and 10 benchmark errors. The earlier audit by gpt-4.1 had found 6 wrong item IDs."
)
b(
    "Wrong item IDs (Haiku only): both reviewers catch 12 of 12 (95% interval 76% to 100%). "
    "Disagreement between samples catches 6 of 12."
)
b(
    "Misreadings: the same model catches 2 of 7 on Haiku and 22 of 31 on the weaker agent. The "
    "stronger model catches 6 of 7 and 28 of 31 (75% to 97%). Disagreement between samples "
    "catches 0 of 7 and 10 of 31."
)
b(
    "Right actions flagged: about 6% for every signal on Haiku. On the weaker agent, 12% for "
    "disagreement, 28% for the same-model review and 18% for the stronger model."
)
p(
    "So self-consistency misses most errors on both agents. A same-model review is enough for "
    "wrong item IDs, and misreadings need a stronger reviewer. The second half of that sentence "
    "has a weakness: Sonnet 5.5 is both the annotator and the stronger reviewer, so the two may "
    "share a view of what counts as a misreading. Scored against the gpt-4.1 audit the stronger "
    "reviewer catches 27 of 31 misreadings, but the two annotators agree poorly on this run "
    "(agent or not: 76%, kappa 0.17)."
)

h("What the agent does with the reviewer's concern (updated)")
img("dec3-2-replays.png", 6.5)
p(
    "With the target run added, the replay at wrong item IDs has 12 cases. With nothing added, "
    "5% of fresh samples make the right call. Told to check the call, 35%. Shown the reviewer's "
    "concern, 86% (95% interval over cases 66% to 100%)."
)
p(
    "Misreadings respond differently. At the 28 misreadings of the weaker agent that the "
    "stronger reviewer flagged, the agent repeated its wrong call in 90% of the original "
    "samples. With the concern shown, 28% of samples make the right call (13% to 43%), 48% "
    "pause to ask or look something up, and 19% repeat the wrong call. The concern mostly stops "
    "the agent; it does not hand it the right answer. The fresh control arm covers different "
    "cases (7 misreadings, 16% right with nothing added), so the size of the gain in right "
    "calls is uncertain. A concern from the same model does less: at the 22 misreadings it "
    "flagged, 20% of samples make the right call, 35% pause and 35% repeat the wrong call."
)
p(
    "A flag on a right action costs a pause. The agent asks or looks something up in 61% of "
    "samples on Haiku once the target run is included (38 cases) and 43% on the weaker agent "
    "(20 cases), where 7% of samples also switch to a wrong call."
)

h("Review inside full episodes (new)")
p(
    "The replay measures the next step, not whether the episode then passes. I built the "
    "review into the agent loop: each call that changes the database is reviewed before it is "
    "sent, a concern goes back to the agent, and the agent's next step is sent whatever it is. "
    "The reviewer speaks once about a given call, so the agent keeps the last word."
)
img("dec3-4-episodes.png", 6.3)
p(
    "I ran three arms on the weaker agent over the 72 training tasks: no review (288 "
    "episodes), review by the same model (288) and review by Sonnet 5.5 (216). The pass rates "
    "are 0.608, 0.635 and 0.667. Matched by task and attempt, the same-model review changes "
    "the pass rate by +0.028 (95% interval -0.045 to +0.097) and the stronger review by +0.032 "
    "(-0.037 to +0.102). Both intervals include zero. The runs rule out a gain above about 10 "
    "points and a loss above about 4, and I cannot claim the review helps."
)
p(
    "The review is not free. The same-model reviewer interrupted 0.56 times per episode, in "
    "41% of episodes, and the stronger reviewer 0.51 times, in 39%. After an interruption the "
    "agent paused to ask or look something up 43% and 45% of the time, made the same call "
    "again 41% and 37% of the time, and changed the call 16% and 18% of the time. An episode "
    "cost $0.030 without review, $0.036 with the same model and $0.058 with Sonnet 5.5."
)
p(
    "I traced every interruption through its stored episode to see why. A call counts as "
    "wrong here when it does not match the answer key, which includes the benchmark's own "
    "errors. Three things explain the small effect."
)
p(
    "First, about half of the failures contain no wrong call. Without review 113 of 288 "
    "episodes failed, and in 52 of them (46%) every call the agent made was in the answer "
    "key. The agent stopped early or told the customer something wrong. A reviewer that reads "
    "calls cannot reach these."
)
p(
    "Second, the agent often executes the wrong call anyway. The same-model reviewer objected "
    "to 59 wrong calls and the stronger reviewer to 66. The agent's next step was usually a "
    "pause, but once the pause was over it executed the same wrong call in 23 of 59 and 27 of "
    "66 cases, about 40%. It switched to a call in the answer key in 21 and 25 cases, and "
    "those episodes passed 15 of 21 and 20 of 25 times. The episodes behind these "
    "interruptions passed 41% and 50% of the time, against 44% and 43% for the same tasks "
    "without review."
)
p(
    "Third, the same-model reviewer misses half of what it is shown. It called 50 of 109 wrong "
    "calls sound. The stronger reviewer called 15 of 81 sound."
)
p(
    "Objections to right calls did little harm to outcomes. The agent executed the right call "
    "anyway in 70 of 81 and 26 of 32 cases, and those episodes passed no less often than the "
    "same tasks without review. Their cost is the extra turns."
)

h("What this does not yet show (updated)")
b(
    "Whether a different response to an objection works better. The trace shows where the "
    "gain is lost, but I have not tested handing the flagged call to the stronger model, or "
    "blocking it, instead of returning a concern."
)
b(
    "Whether the labels are right. All error kinds come from a model annotator, two model "
    "annotators agree poorly on the weaker agent, and no sample has been hand-labelled."
)
b(
    "Anything firm about Haiku's misreadings. There are 7, and 5 of them are on tasks chosen "
    "for disagreement."
)
b(
    "Wrong item IDs on a second agent. The weaker agent made none by the Sonnet audit, so the "
    "86% fix rate rests on one model and 12 cases."
)

h("Runs behind these results (updated)")
table(
    [
        ("Run", "Episodes", "Pass rate"),
        ("Training tasks (72 tasks, 2 attempts)", "144", "0.896"),
        ("Held-out tasks (39 tasks, 2 attempts)", "78", "0.936"),
        ("Target tasks, no intervention (28 tasks, 6 attempts)", "166", "0.873"),
        ("Target tasks, ask at the plan", "160", "0.900"),
        ("Plain agent, one sample (72 tasks, 2 attempts)", "144", "0.854"),
        ("Airline pilot", "60", "0.883"),
        ("Weaker agent (gpt-4.1-mini, 72 tasks, 2 attempts)", "144", "0.674"),
        ("Weaker agent, one sample, no review (72 tasks, 4 attempts)", "288", "0.608"),
        ("Weaker agent, review by the same model (4 attempts)", "288", "0.635"),
        ("Weaker agent, review by Sonnet 5.5 (3 attempts)", "216", "0.667"),
    ]
)

h("Direction after the progress report (new)")
p(
    "What holds on both agents. Self-consistency at the action misses most of the agent's own "
    "errors: 13 of 19 on Haiku and 21 of 31 on the weaker agent. A reviewer that reads the "
    "policy, the conversation and the call catches more than self-consistency for every kind "
    "of error I have. Which reviewer is needed depends on the kind: the same model is enough "
    "for wrong item IDs, and misreadings need a stronger one. What does not carry over is the "
    "fix. Showing the concern repairs a wrong item ID in 86% of samples, but turns a misreading "
    "into a pause more often than into the right call. Inside full episodes neither reviewer "
    "raised the weaker agent's pass rate by an amount I can measure. The results too thin to "
    "carry a conclusion are listed in the section above."
)
p(
    "The definition I propose to commit to. Uncertainty belongs to a decision, not to an agent. "
    "For a proposed action a that changes state at state s, the team's uncertainty is the "
    "probability that a is wrong given what the team can observe: U(s, a) = P(a is wrong | "
    "signals). Each agent contributes a signal and says what it saw. The agent proposing the "
    "action contributes the agreement of its own samples. Every other agent contributes a "
    "verdict on the action from its own view of the context. The estimate is fitted on audited "
    "labels and checked on held-out tasks, as the threshold was. A message that hands work from "
    "one agent to another is treated as an action and reviewed by the agent receiving it, which "
    "is how the definition extends over communication. It leaves out three things: what one "
    "agent believes about what the others are doing, uncertainty about lookups and replies that "
    "change nothing, and errors after the first wrong action in an episode."
)
p("What I still have to find out, in the order that would change the thesis most:")
b(
    "Why detection does not become passes. I will trace the interrupted episodes to see how "
    "often the flagged call was an error, what the agent did, and how the episode ended. If "
    "the agent cannot use a concern about a misreading, the flagged decision has to go to "
    "someone else, a stronger model or a human, which is the intervention in the proposal."
)
b(
    "Whether the reviewer's catches survive human labels. I will hand-label a sample of the "
    "audit, starting with the weaker agent."
)
b(
    "What a reviewer has to see. I will rerun the review with parts of the context removed "
    "(policy only, conversation without lookups, call only). This is the step toward teams, "
    "where no agent sees everything."
)
b(
    "Whether a second reviewer adds anything beyond the first, and whether it has to be a "
    "different model."
)
b("Whether any of this holds on longer tasks with cleaner labels.")
p(
    "What has to change in the harness. The orchestrator already takes K workers, but each "
    "worker is sampled on the same full conversation and their votes are pooled, so K workers "
    "are an ensemble and not a team. The plan measurement is limited to one worker, and the "
    "reviewer sits in the agent loop outside the orchestrator. I would change one thing per "
    "experiment:"
)
b(
    "Put the reviewer behind the interface the orchestrator already has for consulting "
    "someone, so a same-model reviewer, a stronger model and a human are interchangeable, and "
    "record one verdict per reviewer."
)
b(
    "Give each agent an explicit view of the context and run two reviewers with different "
    "views. Combine their verdicts and the acting agent's U with a fitted model instead of a "
    "vote. This tests whether a second agent adds catches."
)
b(
    "Split the acting role: one agent talks to the customer and hands lookups and calls to "
    "workers that see only their subtask. Each handoff is recorded and reviewed as a decision."
)
p(
    "Labelling carries over because every call that changes the database still passes one "
    "gate and is compared with the answer key. What is new is attribution: the first message, "
    "from any agent, that contains the wrong value. The fixed-state replay carries over if a "
    "state is the database plus every agent's message history, and a replay resamples one agent "
    "with the others held fixed."
)
p(
    "Benchmarks. I recommend the banking domain that ships with the tau2 package I already use "
    "(tau-Knowledge, arXiv 2603.04370). It has 97 tasks with about 10 expected actions each "
    "(up to 37) against about 5 in retail, 88 of them graded on the final database state, and the best "
    "published pass rate I found is about 55%. The agent has to find the right procedure in "
    "698 documents before it can act, which splits naturally into retrieving, reading the "
    "policy and executing. It uses the same orchestrator, simulated customer and answer-key "
    "format, so I estimate one to two weeks to adapt the harness. Cost per episode is not "
    "measured and will be higher than retail, so I would pilot 10 tasks first. For the team "
    "phase the second choice is AppWorld (arXiv 2407.18901): about 750 tasks over 9 apps, checked by "
    "tests on the final state, with saving and loading of state built in. It has no answer-key "
    "actions, so the first wrong action would have to be found by replay, which I estimate at "
    "three to four weeks. I would not use tau2 telecom (the customer makes most of the "
    "changes, about one agent action per task), TheAgentCompany (self-hosted services, $0.60 "
    "to $6 per task) or MultiAgentBench (scored by a model). These figures come from the "
    "papers and project pages and I will check them again before citing them."
)
p(
    "Recommendation. Keep one acting agent until the hand labels are done and I know why "
    "the review does not convert. The next intervention to test is handing a flagged decision "
    "to the stronger model instead of returning a concern. Then move the agent and reviewer to "
    "the banking domain, and make the reviewer with a restricted view the first team "
    "experiment. The thesis claim becomes: which signal "
    "catches which kind of error, and what a second agent has to see to catch what the first "
    "cannot."
)

h("Questions for Prof. Cohen (updated)")
b(
    "Is it acceptable to define uncertainty per decision, as the probability that a proposed "
    "action is wrong given signals from several agents, and to leave out what agents believe "
    "about each other?"
)
b(
    "Self-consistency is the baseline you recommended and it misses systematic errors here. "
    "Should I try another way of eliciting it before treating that as a finding?"
)
b(
    "Showing the reviewer's concern to the agent is an intervention we have not discussed. "
    "Does it count as the intervention, or should the human or stronger model take the "
    "decision once the reviewer flags it?"
)
b(
    "The agent and reviewer are a two-agent system. Is a fixed reviewer architecture a narrow "
    "enough claim for the multi-agent part, or should the thesis stay with one agent?"
)
b(
    "The stronger reviewer and the annotator are the same model. How many hand labels would "
    "you want before trusting the audit?"
)
b("Is moving to the banking domain next term reasonable, or should I stay on retail?")
b("Should results be reported on audited errors only, or on all labelled errors as well?")

h("Plan for the progress report")
p("The report is about 10 pages, organised as current progress toward the goal above.")
b(
    "Problem definition (1 page): the question from the proposal, and why it reduces to "
    "finding a reliable signal for one agent."
)
b(
    "Related work (1.5 pages): self-consistency, self-reported confidence, calibration, "
    "selective prediction, learning to defer, verification of calls that change state, and the "
    "tau-bench benchmarks."
)
b(
    "Methodology (2.5 pages): the task, the uncertainty measure and threshold fit, the audit "
    "of labelled errors, the review signal and the fixed-state replay."
)
b(
    "Initial results (3.5 pages): where agreement between samples falls short and why, what "
    "the review catches by kind of error on both agents, and what the replay shows, including "
    "the negative result on asking the customer."
)
b(
    "Limits and next steps (1.5 pages): sample size, annotator reliability, the null "
    "result in full episodes, and the direction above."
)

doc.save(HERE / "progress-and-plan-v4.docx")
print("wrote", HERE / "progress-and-plan-v4.docx")
