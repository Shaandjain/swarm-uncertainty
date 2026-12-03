"""Build the progress report as a .docx: uv run --with python-docx python report/build_report.py

Draft 1. The numbers in the text are the printed output of scripts/signals.py,
scripts/subsample.py, scripts/intervene.py, scripts/inepisode.py, scripts/trace.py and
scripts/handoff.py on the archived runs. Figures come from meeting/nov27_figures.py. Numbers
quoted from other papers were read through a fetch tool and are listed in report/TO_CHECK.md
until checked against the PDFs. Writes report/progress-report-draft1.docx.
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


def table(rows: list[tuple[str, ...]]) -> None:
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            cell = t.cell(i, j)
            cell.text = text
            for run in cell.paragraphs[0].runs:
                run.font.name = FONT
                run.font.size = Pt(11)
                run.bold = i == 0
    doc.add_paragraph()


doc.add_heading("When should an agent hand a decision to someone else?", level=0)
p("MIE498 progress report, draft 1. Shaan Jain. Supervisor: Prof. Eldan Cohen. December 2026.")

lede(
    "An agent that is wrong the same way every time looks certain. That one fact explains most "
    "of what I found this term, and it changes what the second half of the thesis should test."
)
p(
    "I set out to measure an agent's uncertainty by sampling its next action several times and "
    "counting how often the samples agree. On the retail tasks of tau-bench this signal "
    "separates right actions from wrong ones only weakly (AUROC 0.61 and 0.60 on two agents). "
    "The reason is specific. When the agent picks the wrong item ID, its samples scatter and "
    "the signal fires. When it misreads what the customer asked or what the policy allows, all "
    "ten samples make the same wrong call. A second model that reads the policy, the "
    "conversation and the proposed call catches most of these misreadings: 28 of 31 on the "
    "weaker agent, against 10 of 31 for sampling."
)
p(
    "Detection did not turn into passed tasks. With the reviewer running inside live episodes "
    "and its concern returned to the agent, the pass rate moved from 0.608 to 0.667, a matched "
    "difference of +0.032 with a 95% interval from -0.037 to +0.102. I traced every "
    "interruption to find out why. The agent goes on to execute about 40% of the wrong calls "
    "the reviewer objects to. So the open question is no longer how to measure uncertainty. It "
    "is who should hold the decision once a call is flagged, which is the question my proposal "
    "asked in the first place."
)

h("1. The problem, and how the scope changed")
lede(
    "The proposal asked how swarms of agents model uncertainty. This report answers a narrower "
    "question about one agent, on purpose."
)
p(
    "My proposal was motivated by a deployment problem I saw as a forward-deployed engineer: "
    "agents are being given whole workstreams, and the blocker is less often capability than "
    "knowing when the agent should stop and involve someone. It proposed three conditions on "
    "tau-bench [1]: a swarm that runs alone, a swarm that can escalate to a stronger model, and "
    "a swarm that can escalate to a human. It also proposed a second thread on memory for "
    "long-running swarms."
)
p("Three things changed, and I want them stated plainly because they define what follows.")
b(
    "One agent, not a swarm. On October 9 Prof. Cohen pointed out that a multi-agent setting "
    "and human intervention together confound what is being measured: uncertainty could be "
    "each agent's own, or about what the other agents are doing, and heterogeneous agents "
    "differ in how well they can measure either. I fixed the setting to a single agent. The "
    "literature since supports the choice on other grounds. A controlled study of 260 agent "
    "configurations finds coordination hurts on sequential, tool-heavy tasks [34], and "
    "Anthropic's own account of multi-agent systems reports weak coordination on dependent "
    "work and same-model agents failing together [35]. A retail conversation is sequential "
    "and tool-heavy."
)
b(
    "One definition of uncertainty. He also asked for a single, stated definition, since there "
    "are dozens and each gives a different answer. I use self-consistency over the agent's own "
    "next action, defined in section 3."
)
b(
    "The memory thread is out of scope. I did no work on it and do not plan to. Hypotheses H1 "
    "(swarms beat single agents) and H4 (memory) from the proposal are dropped."
)
p(
    "What survives is the core of the proposal: the three conditions, now for one agent. The "
    "autonomous condition is measured. The stronger-model condition is built and running. The "
    "human condition is built as a test bench and has not been run. The multi-agent idea "
    "returns in a small and specific form: an agent, a reviewer and a supervisor are three "
    "roles, and the thesis studies that one architecture, not multi-agent uncertainty in "
    "general."
)

h("2. What is already known")
lede(
    "Each of my three findings has a precedent in a neighbouring setting. None has been "
    "measured where I measured it."
)
p(
    "Agreement between samples assumes errors scatter. Self-consistency was introduced to "
    "improve accuracy by voting over sampled reasoning paths [3], and became a standard "
    "black-box confidence signal [7]. Semantic entropy generalises it to free text by "
    "clustering answers that mean the same thing [4, 5], and SelfCheckGPT applies the same "
    "idea to hallucination detection [6]. All of these rest on one premise, stated outright in "
    "[6]: what a model knows it reproduces consistently, and what it invents diverges. The "
    "Nature paper on semantic entropy scopes its claim to arbitrary errors for this reason "
    "[5]. Tan et al. name the exception, self-consistent errors, and show on question "
    "answering that they do not shrink as models grow and that every detection method they "
    "test struggles with them [9]. My first finding is that failure mode, in a multi-turn "
    "tool-calling agent, with a count of how often it occurs."
)
p(
    "On agents the published numbers look like mine. Ye et al. evaluate uncertainty for "
    "function calling by clustering sampled calls, as I do, and find multi-sample methods no "
    "better than single-sample ones on a single-step benchmark [10]. On tau2-bench retail "
    "itself, Oh et al. report AUROCs of 0.58 to 0.60 for likelihood, entropy and verbalised "
    "confidence with a current model and call the results close to random [11], and the "
    "TRACER paper reports 0.53 to 0.62 for semantic entropy [12]. Oh et al. did not run a "
    "sampling-based estimator because of its cost. I did, and it lands in the same place. An "
    "AUROC near 0.6 on this benchmark is the state of the field, not a bug in my setup. Prof. "
    "Cohen said as much on November 20: nobody knows how to get reliable certainty out of "
    "these models."
)
p(
    "A checker helps when it is sounder than the thing it checks. Models are poor at "
    "correcting their own reasoning without outside feedback [13, 14], and a survey of the "
    "area concludes self-correction works when the feedback is reliable and external [15]. "
    "Judges also share their blind spots with similar models [16]. That predicts my second "
    "finding, that a reviewer of the same model misses misreadings a stronger one catches. "
    "The design itself is no longer new. Two 2026 papers put a second-model reviewer in front "
    "of tool calls on tau2-bench [17, 18], and SABER shows that state-changing calls are where "
    "episodes are decided [19], which is why I review only those. PolicyGuard's own retail "
    "result is nearly flat, 0.596 to 0.605 on its strictest metric [17]. I read that as the "
    "same pattern I see: detection improves and the pass rate barely moves."
)
p(
    "Feedback is not uptake. Jiang et al. show that models resist correct, targeted feedback "
    "on question answering, most of all when they were confident [20]. This runs against an "
    "older result that correction is easy once the error is located [21]. My third finding "
    "sides with [20] and adds a number I did not find in any paper I opened: the rate at which "
    "a tool-calling agent goes on to execute a call its reviewer objected to. The AI control "
    "literature offers the alternatives. When a monitor flags an action, the protocol does not "
    "advise the agent. It defers to a trusted model, resamples, or audits with scarce human "
    "labour [22, 23]."
)
p(
    "Deferral has a theory, built for a simpler problem. Selective classification trades "
    "coverage, the share of cases a model handles itself, against the error on those cases "
    "[24, 25]. Learning to defer adds that the value of handing off depends on who receives "
    "the case, and that the receiver is imperfect too [26, 27]. Ren et al. use this to make a "
    "robot ask for help only when needed [28], and model cascades send hard queries to a "
    "costlier model [38, 39]. These frameworks assume one prediction with one label. An "
    "episode here has several irreversible steps and a third option that is neither acting "
    "nor deferring, which is asking the customer. A new benchmark measures whether agents ask "
    "for help at the right time, in coding and SQL [29], and the nearest work on tau2-bench "
    "escalates to a heavier workflow, not to another decision-maker [30]. I found no paper "
    "that measures intervention rate against task success on this benchmark, or what a "
    "stronger model does with a decision handed to it."
)
p(
    "The benchmark is noisier than its headline numbers suggest. The tau2-bench authors "
    "measured their own user simulator and found errors in 40% of retail conversations, 12% "
    "of them critical [2]. Two human studies on tau-bench retail find that the simulated user "
    "shifts agent success by up to 9 points depending on the model that plays it [31], and "
    "that simulators are more cooperative than people [32]. A corrected task set fixes 28 "
    "retail answer keys [19]. This matters for how I label errors and for how much any "
    "pass-rate difference can be trusted [33]."
)

h("3. Method")
lede(
    "Everything is measured at the moment the agent is about to change the database, and "
    "every claim about an intervention has a control."
)
p(
    "Setting. I use the retail domain of tau2-bench (package tau2, data version 1.0.1). A "
    "simulated customer, played by GPT-4.1, talks to an agent that has the store's policy and "
    "its tools. An episode passes when the final database matches the task's goal state. I "
    "run two agents, Claude Haiku 5.5 and the weaker GPT-4.1 mini, on 72 training tasks with "
    "three or four attempts each. A decision point is any step at which the agent is about to "
    "make a write or a transfer."
)
p(
    "Uncertainty. At each decision point I sample the agent's next action N times from the "
    "same state, group the samples that call the same tool with the same arguments, and "
    "define U as one minus the share of the largest group. With N = 10, nine matching samples "
    "give U = 0.1. This is self-consistency on the decision itself, as Prof. Cohen advised on "
    "November 6, and not a confidence the model reports."
)
p(
    "Labels. An action is wrong when it does not match any unused action in the task's answer "
    "key, and I score only up to the first wrong action in an episode. A wrong action is not "
    "always the agent's fault, so a model annotator reads each one and assigns it to the "
    "agent (a wrong identifier, or a misreading of the request or policy) or to the benchmark "
    "(the simulated customer, the answer key, or my labelling). On the weaker agent it "
    "attributes 10 of 41 wrong actions to the benchmark, in line with [2] and [19]."
)
p(
    "Reviewer. A second model reads the policy, the conversation with the agent's lookups, "
    "and the proposed call, and answers sound, unsure or wrong with a reason. It never sees "
    "the answer key. I fixed the prompt before reading any of its answers and have not tuned "
    "it. Anything other than sound is a flag."
)
p(
    "Two ways to test an intervention. Whole episodes are noisy: two attempts at the same "
    "task under the same condition disagree on pass or fail 22% of the time. So I first test "
    "at a fixed state. I rebuild the conversation just before a flagged call, apply the "
    "intervention, sample the next step ten times, and compare with fresh samples from the "
    "same state with nothing added. Only then do I run full episodes, matched by task and "
    "attempt against a no-review arm, with a task-level bootstrap interval, following [33]."
)

h("4. Results")
lede("Sampling sees wavering. It does not see a misreading.")
p(
    "Across the two agents, ten-sample disagreement gives an AUROC of 0.61 (95% interval 0.48 "
    "to 0.82) on Haiku 5.5 and 0.60 (0.51 to 0.69) on GPT-4.1 mini. Splitting the errors by "
    "kind shows where it fails. Haiku made 19 errors of its own before any other mistake in "
    "the episode: 12 wrong identifiers and 7 misreadings. The samples disagreed on 6 of the "
    "12 wrong identifiers and on none of the 7 misreadings. The weaker agent's errors were "
    "all misreadings, 31 of them, and sampling flagged 10. Halving the samples to five loses "
    "little because there was little to lose. No plan-level aggregate of step uncertainties "
    "(mean, product, minimum, maximum) predicts episode success with an interval that "
    "excludes chance."
)
img(
    "dec3-1-kinds.png",
    "Figure 1. Share of each kind of error that each signal flags, for the two agents.",
)
lede("A reviewer sees most of them, if it is a stronger model.")
table(
    [
        (
            "Signal",
            "Haiku: wrong IDs",
            "Haiku: misreadings",
            "Mini: misreadings",
            "Mini: right actions flagged",
        ),
        ("Samples disagree", "6 of 12", "0 of 7", "10 of 31", "12%"),
        ("Review, same model", "12 of 12", "2 of 7", "22 of 31", "28%"),
        ("Review, Sonnet 5.5", "12 of 12", "6 of 7", "28 of 31", "18%"),
    ]
)
p(
    "Checking an identifier against the conversation is easy for any model. Catching a "
    "misreading takes a reader that does not share the agent's reading, which is what [16] "
    "would predict. The reviewer is not free: it objects to 18% to 28% of the weaker agent's "
    "correct actions. I have not yet separated whether the stronger reviewer wins because it "
    "is stronger or because it reads the conversation fresh."
)
lede("Feedback fixes wrong identifiers and not misreadings.")
p(
    "At the 12 states where Haiku was about to use a wrong identifier, fresh samples make the "
    "right call 5% of the time. Told to check the call, 35%. Shown the reviewer's reason, 86% "
    "(66% to 100%). Misreadings do not respond this way. At the 28 misreadings the stronger "
    "reviewer flagged on the weaker agent, the agent shown the reason makes the right call "
    "28% of the time (13% to 43%), pauses to ask or look something up 48%, and repeats the "
    "same wrong call 19%. With nothing added the right call comes 16% of the time."
)
img(
    "dec3-2-replays.png",
    "Figure 2. What the agent does next at flagged states, with and without the reviewer's reason.",
)
lede("Inside full episodes, the reviewer does not measurably raise the pass rate.")
table(
    [
        (
            "Arm (GPT-4.1 mini agent)",
            "Episodes",
            "Pass rate",
            "Matched difference (95% interval)",
            "Interruptions per episode",
            "Cost per episode",
        ),
        ("No review", "288", "0.608", "", "", "$0.030"),
        ("Review by the same model", "288", "0.635", "+0.028 (-0.045 to +0.097)", "0.56", "$0.036"),
        ("Review by Sonnet 5.5", "216", "0.667", "+0.032 (-0.037 to +0.102)", "0.51", "$0.058"),
    ]
)
p(
    "Both intervals include zero. The runs rule out a gain above about 10 points and a loss "
    "above about 4. I cannot claim the review helps, and I want to be exact about that, "
    "because the detection numbers above make it tempting to."
)
lede("The gain is lost in three places, and the largest is the agent's last word.")
p(
    "I followed every objection through its stored episode. First, about half of the failures "
    "are out of the reviewer's sight: of 113 failed episodes without review, 52 contain no "
    "call that departs from the answer key. The tau-bench authors' own failure analysis has a "
    "category for wrong information given to the customer [1], which overlaps this. Second, "
    "the agent overrides correct objections. The stronger reviewer objected to 66 wrong "
    "calls. The agent usually paused, and once the pause was over it executed the same wrong "
    "call in 27 of the 66. It switched to a call in the answer key in 25, and 20 of those "
    "episodes passed. The same-model reviewer shows the same split, 23 of 59 and 21 of 59. "
    "Third, the same-model reviewer called 50 of 109 wrong calls sound. Objections to correct "
    "calls cost turns but not passes: the agent made the correct call anyway in 70 of 81 and "
    "26 of 32 cases."
)
p(
    "So the weak link is not detection. It is that a warning leaves the decision with the "
    "agent that made the mistake, and that agent is, in the sense of [20], confident."
)
lede("First test of a supervisor: it stops the wrong call, and mostly does not make the right one.")
p(
    "I built the next condition from the proposal. When the reviewer flags a call, the "
    "decision goes to a supervisor whose ruling is carried out: approve, replace, or hold. The "
    "agent cannot make a held call at that step. With Sonnet 5.5 as supervisor taking the "
    "step itself at the same 28 misreadings, it makes the flagged wrong call 5% of the time, "
    "down from 19% with feedback and 73% with nothing. But it makes the answer-key call only "
    "7% of the time. In 88% of its steps it pauses, usually to ask the customer. Handed 12 "
    "correct calls the reviewer had objected to, it also paused on 58%."
)
p(
    "I did not expect this, and I think it is the most interesting result so far. A stronger "
    "model, given the decision, mostly declines to make it. One reading is that the missing "
    "information is with the customer and not in the transcript, in which case no supervisor "
    "who only reads can do better, model or human. A fixed state cannot tell whether a pause "
    "ends in a passed task. The full-episode run of this condition was in progress when I "
    "wrote this draft and its result is not included."
)

h("5. What I am not claiming")
b(
    "That the labels are right. Every error kind comes from a model annotator. Two annotators "
    "agree on agent-or-benchmark 76% of the time on the weaker agent, with kappa 0.17. No "
    "sample has been hand-labelled yet."
)
b(
    "That the findings generalise. They rest on 19 errors from one agent and 31 from another, "
    "in one domain of one benchmark whose simulated customer is known to err [2, 31, 32]."
)
b(
    "That the mechanism is new. Self-consistent errors [9], shared blind spots [16] and "
    "feedback resistance [20] are established. What I add is their measurement in a "
    "tool-calling agent, the error-kind breakdown, and the override rate."
)
b(
    "That review or handoff improves task success. No whole-episode comparison so far has an "
    "interval that excludes zero."
)

h("6. Next steps")
lede(
    "The second term tests the proposal's two escalation conditions properly, with the human "
    "last because human attention is the scarce resource."
)
b(
    "Finish the supervisor condition in full episodes and compare it with the no-review and "
    "feedback arms on matched tasks. This is the first test of H3 from the proposal."
)
b(
    "Run the human condition. I built a blind bench of 40 flagged calls, 28 misreadings and "
    "12 correct calls, on which a person approves or blocks each call and is timed. I will "
    "rule on it first, then decide whether a person inside live episodes is worth the cost. "
    "This is H2. People who approve an AI's suggestions tend to over-accept them, wrong ones "
    "included [37], so I will not treat the human as an oracle."
)
b(
    "Report results as a risk-coverage curve [24, 25]: the error rate on the decisions the "
    "agent keeps against the share it hands off. This is the plot Prof. Cohen asked for on "
    "November 6, and it puts the three conditions on one axis with the intervention rate."
)
b(
    "Hand-label a sample of the audit, the weaker agent first, and re-score against the "
    "corrected retail answer keys [19]."
)
b(
    "Classify the failures that contain no wrong call, and test whether the reviewer should "
    "also read the agent's final message to the customer."
)
b(
    "Separate strength from independence in the reviewer by removing parts of its context, "
    "then pilot ten tasks of the tau2 banking domain [36], where current models pass about a "
    "quarter of tasks and there is more room to measure an effect."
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

out = HERE / "progress-report-draft1.docx"
doc.save(out)
print(f"wrote {out}")
