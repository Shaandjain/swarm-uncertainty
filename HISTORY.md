# Project history

A running log of what was run, what it showed and what was decided, newest last. Add an entry
whenever a run finishes or the plan changes. Run outputs live in `archive/` (see
`archive/INDEX.md`); figures and their scripts live in `meeting/`.

## Starting a session

```bash
uv sync
scripts/get_data.sh                          # tau2-bench task data into ./data
uv run python scripts/archive.py restore     # unpack every archived run into ./runs
export TAU2_DATA_DIR=./data
```

Keys are read from `SWARM_ANTHROPIC_API_KEY` and `OPENAI_API_KEY`. After any run, audit,
review or replay: `uv run python scripts/archive.py`, then commit `archive/`.

## Where the outputs are

- `archive/*.tar.gz`: one archive per run, holding `episodes.jsonl`, `decisions.jsonl` (every
  sampled proposal), `sims/` (every message of every episode), and any `audit-*`, `review-*`,
  `replay-*` and `intervene-*` files.
- Outputs of runs made before November 20 (s0, s1, s2, s3 with five samples, and a first
  s3-n10 train run) were not kept. Their numbers survive only in `meeting/make_figures.py` and
  in the commit messages.

## Log

### September 2026: proposal

How do teams of agents model uncertainty on long tasks, and which interventions (a human, a
stronger model) turn a good estimate into better results? Four hypotheses: teams beat single
agents (H1), a human helps most on uncertain tasks (H2), a stronger model gives part of that
benefit at lower cost (H3), keeping earlier work in reach preserves performance (H4).

### October 9: meeting with Prof. Cohen

- A team plus human intervention confounds the measurement. One agent with human intervention
  is a clean problem.
- Fix one definition of uncertainty. Self-consistency was suggested as the simple choice.
- Decision: one agent, self-consistency, tau2-bench retail.

### October 10 to 17: harness

Orchestrator that samples N proposals at each state-changing action, clusters equivalent
actions and records agreement. Conditions s0 (one sample), s1 (five samples, shadow), s2
(escalate to the answer key), s3 (also measured at the plan).

- A first AUROC of 0.90 was a clustering bug (transfers with different summaries counted as
  different actions). Fixed, it fell to 0.48.

### November 6: meeting with Prof. Cohen

- Asked for: accuracy at each certainty level with counts, a fitted threshold, plan-level
  aggregates (mean, product, min, max) against task success.
- Raised: confidently wrong cases may be poor elicitation, not poor calibration.

### November 20: train, test and target runs

Agent Claude Haiku 5.5, ten samples per decision.

- Train 144 episodes, pass rate 0.896. Test 78 episodes, 0.936.
- Fitted plan threshold U >= 0.4 for at most 0.25 calls per episode: catches 4 of 14 wrong
  plans on train, 1 of 6 on test.
- Episode-level AUROC: about 0.50 from action decisions, 0.62 to 0.69 from plan decisions
  with intervals that include 0.5.
- Asking the customer at the plan (s4) against no intervention (s3) on 28 target tasks:
  +0.031 pass rate, 95% interval -0.031 to +0.086. Both runs stopped at their $15 cap (166
  and 160 of 168 episodes).
- Two attempts at the same task under the same condition disagree on pass or fail 22% of the
  time, so whole-episode comparisons cannot detect effects of this size.

### November 20: audit, review and replay

- Audit (Sonnet 5.5) of 70 wrong actions: 15 wrong item ID after a correct plan, 13 misread
  request or policy, 42 benchmark errors.
- Resampling at a wrong-ID error repeats the same wrong ID in 88% of samples.
- Review of each call (train and test, 8 of the agent's own errors): the same model catches 7
  and flags 1.9% of right actions; Sonnet 5.5 catches 8 and flags 3.1%. Agreement between
  action samples catches 2.
- Replay at the 6 wrong-ID states: nothing added 0% right, told to check the call 22%, shown
  the reviewer's concern 83%. On flagged right actions the agent pauses in 43% of samples.
- Pilots: airline 0.883 pass rate (no extra headroom); gpt-4.1-mini on retail 0.683.
- Anthropic credits ran out. Unfinished: Sonnet review of the target run (37 of 317 actions),
  feedback replay on the target run (9 of about 35 states).

### November 20: meeting with Prof. Cohen

Progress report is about 10 pages: problem definition, literature, methodology, initial
results, next steps. Graded on progress against what could reasonably be expected; a negative
result counts.

### November 26: meeting document

Google Doc "MIE498: progress and plan (v2)" with figures from `meeting/nov27_figures.py`.
Direction proposed: which signal identifies which kind of error, with self-consistency as the
baseline that misses systematic errors.

### December 3: weaker agent, archive and handoff

- gpt-4.1-mini on the 72 training tasks: 144 episodes, pass rate 0.674, 150 scored actions,
  41 wrong. Audit and reviews used OpenAI models because the Anthropic key had no credits.
- Audit by gpt-4.1 (provisional): 31 misreadings, 6 wrong item IDs, 4 benchmark errors.
- Review by the same model catches 5 of 6 wrong IDs and 18 of 31 misreadings and flags 26% of
  right actions. Agreement between action samples catches 14 of 37 and flags 12%.
- Annotators disagree: on the 15 wrong actions of the Haiku train run, gpt-4.1 and Sonnet 5.5
  agree on agent-or-not for 10 (kappa 0.40); on the 7 in test they agree on all 7.
- Reading: the review result holds for wrong item IDs and is weaker for misreadings.
- New Anthropic key added to the environment (funded by Casper); it takes effect in a new
  session. Runs are now archived per run in `archive/`. `HANDOFF.md` briefs the next session.

### December 3 (second session): finish line, review inside episodes, direction

Spend this session: $24.49 recorded (about $14 Anthropic and $10 OpenAI; the split is estimated). No config cap was reached.

- Keys: Haiku 5.5, Sonnet 5.5, gpt-4.1-mini and gpt-4.1 all answered at the start. OpenAI
  credits ran out later in the session ("You have no credits remaining"); one-line test calls
  still pass, real runs fail.
- Target run: Sonnet review complete (317 actions, $5.68 for the 280 new) and feedback replay
  complete (35 flagged states, $0.52). At its 6 wrong-ID states the concern gives 88% right
  calls.
- Haiku pooled over train, test and target, 19 own errors (12 wrong IDs, 7 misreadings):
  action samples disagree on 6 of 12 and 0 of 7; same-model review flags 12 of 12 and 2 of 7;
  Sonnet flags 12 of 12 and 6 of 7. Each flags about 6% of 612 right actions. Replay at the 12
  wrong-ID states: nothing added 5% right, told to check 35%, concern shown 86% (66 to 100).
- Plain-agent baseline rerun (`configs/s0.yaml`, `runs/train/s0`): 144 episodes, pass rate
  0.854, $3.47. Against s3-n10 on the same tasks: +0.042 (-0.014 to +0.104).
- Five-sample result rebuilt with `scripts/subsample.py` (first n proposals of each decision).
  Haiku train and test at the action: 1 of 8 errors flagged with five samples, 2 of 8 with
  ten. gpt-4.1-mini: 8 of 31 and 10 of 31.
- Weaker agent, Sonnet audit ($0.83): 31 misreadings, 0 wrong IDs, 10 benchmark errors.
  Against the gpt-4.1 audit: category agreement 0.34, agent-or-not 0.76 (kappa 0.17).
  Sonnet review ($3.06) flags 28 of 31 misreadings and 18% of right actions; same model 22 of
  31 and 28%; action samples 10 of 31 and 12%.
- Weaker agent replays (completed in the third pass, below): control (25 states) and feedback from Sonnet (54 states) are complete.
  At 28 flagged misreadings the concern gives 28% right calls, 48% pauses, 19% the same wrong
  call. Verify (18 of 25 states) and feedback from the same model (45 of 58) are INCOMPLETE:
  the rest failed on OpenAI rate limits and then credits. Rerun both; the script rewrites the
  whole file.
- Review inside full episodes: built (`review.py`, `agent.py`, `review_model` in the config,
  `scripts/inepisode.py`, configs `r0-mini`, `r1-mini-same`, `r1-mini-sonnet`). The runs under
  `runs/inepisode` are INCOMPLETE: 53 of 288, 47 of 288 and 91 of 216 episodes when the OpenAI
  credits ran out. No pass-rate result. Interruptions so far: 0.26 per episode (same model),
  0.52 (Sonnet). Resume each with `run.py configs/<name>.yaml --out runs/inepisode --resume
  --workers 2`; about $25 of OpenAI credit, plus about $9 of Anthropic for the Sonnet arm.
- Meeting document: version 3 uploaded as a new Google Doc because of new figures, id
  `18uz_lBVcQbhxnkSeCmUG-gyoxKFZX9uzf58EXPbC4Bk`, built by `meeting/build_doc.py`. Version 2
  carries a note pointing to it. It ends with the direction after the report and the questions
  for Prof. Cohen.
- No meeting with Prof. Cohen after November 20 is recorded in Wispr Flow.

### December 3 (third pass): full-episode runs and replays completed

OpenAI was topped up by $25. Spend in this pass: $24.82 ($23.28 on the three arms, $1.54 on
the two replays). Session total $49.31. No config cap was reached in any invocation.

- Review inside full episodes, gpt-4.1-mini, 72 training tasks, all arms complete:
  no review 288 episodes, pass rate 0.608; review by the same model 288, 0.635; review by
  Sonnet 5.5 216, 0.667. Matched by task and attempt: same model +0.028 (95% interval -0.045
  to +0.097), Sonnet +0.032 (-0.037 to +0.102). Neither is distinguishable from zero.
- Interruptions per episode: 0.56 (same model, 41% of episodes), 0.51 (Sonnet, 39%). After
  an interruption the agent paused 43% and 45% of the time, made the same call 41% and 37%,
  and changed the call 16% and 18%. Cost per episode $0.030, $0.036 and $0.058.
- Weaker-agent replays, now complete with no failed states. Verify, 7 misreadings: 20% right
  calls (control 16%). Feedback from the same model, 22 misreadings: 20% right calls, 35%
  pauses, 35% the same wrong call.
- Reading: the reviewer detects the errors offline, but returning its concern to this agent
  does not measurably raise the pass rate. Not yet separated: the agent repeating its call,
  pauses the simulated customer cannot resolve, and flags on right actions.
- Meeting document: version 4, id `1afpM00WfWke7YGI6LtzuONWpDH8E9KMJotcvUv4dDOg`. Versions 2
  and 3 carry a note pointing to it.

### December 3 (fourth pass): trace of the interrupted episodes

No model calls, no spend. `scripts/trace.py` re-labels every decision in `runs/inepisode`
against the answer-key actions still unused and follows each interruption to the call the
agent finally executed. "Wrong" means not in the answer key, so it includes benchmark errors.

- Failures without a wrong call: no review, 52 of 113 failed episodes (46%) had every call in
  the answer key; 48 of 105 with the same-model reviewer, 36 of 72 with Sonnet. A reviewer of
  calls cannot reach these.
- Reviewer objections in the episodes: same model 54% of wrong calls (59 of 109) and 33% of
  right calls (81 of 245); Sonnet 81% (66 of 81) and 17% (32 of 192).
- After an objection to a wrong call the agent finally executed the same wrong call in 23 of
  59 (same model) and 27 of 66 (Sonnet); a call in the answer key in 21 and 25, passing 15 of
  21 and 20 of 25; another wrong call in 9 and 7. Episodes passed 41% and 50%, against 44%
  and 43% for the same tasks and attempts without review.
- After an objection to a right call the agent executed it anyway in 70 of 81 and 26 of 32;
  those episodes passed 74% and 69%, against 54% and 52% without review. That gap is
  selection, not an effect of the review.
- Reading: the gain is lost in three places. Half of failures are outside what the reviewer
  sees, the agent overrides about 40% of correct objections, and the same-model reviewer
  misses 46% of wrong calls. False objections cost turns but not passes.
- Meeting document version 4 edited in place with these paragraphs (text only).

### December 3 (fifth pass): handoff scaffolding and a first fixed-state test

Spend $3.50 (Anthropic key only). Session total $52.81.

- `src/swarm_uncertainty/handoff.py`: a supervisor takes a flagged call instead of the agent.
  Rulings are approve, replace or hold, and the agent carries them out; a held call cannot be
  made at that step. `ModelSupervisor` is a model that takes the step itself with the agent's
  instructions and tools. Config fields `handoff_model`, `max_handoffs` (default 3). Notes to
  the model and the agent were fixed before any ruling was read. 9 new tests, 122 pass.
- `scripts/handoff.py`: `model` runs a model supervisor at fixed states; `export` writes a
  page for a person (`handoff/bench.html`, 40 cases in seeded order, no labels: the 28
  misreadings Sonnet flagged on the weaker agent and 12 of its flags on right calls); `score`
  scores the person's rulings against `handoff/bench-key.json`.
- First test, Sonnet 5.5 as supervisor, 3 steps per case, `runs/mini/s3-n10-mini`:
  28 misreadings: answer-key action 7%, hold (ask or look up) 88%, the flagged wrong call 5%,
  another wrong call 0%. Same states with the concern returned to the agent: 28%, 48%, 19%,
  5%. With nothing added (7 states): 16%, 4%, 73%, 7%.
  12 flagged right calls: answer-key action 42%, hold 58%.
- Reading: the stronger model almost never makes the wrong call, but it rarely makes the
  answer-key call either. It pauses. A fixed state cannot say whether the pause ends in a
  pass, so this needs full episodes (`configs/r2-mini-sonnet-handoff.yaml`, not run: about
  $13 for 216 episodes, mostly on the OpenAI key).
- No person has used the bench yet.

### December 3 (sixth pass): literature search and progress report, draft 1

No model spend on the keys (searches ran inside the session).

- Four literature searches, each paper opened and checked: uncertainty estimation, one model
  checking another, deferral, and the benchmark. What they change:
  the consistent-error failure is already named for question answering (Tan et al., EMNLP
  2025); AUROC near 0.6 on tau2-bench retail is what two 2026 papers report for other signals;
  a second-model reviewer before tool calls on tau2-bench exists (PolicyGuard, Reinforced
  Agent, both 2026) with a near-flat retail result; feedback resistance is known for question
  answering (Feedback Friction). Not found in any opened paper: the rate at which a
  tool-calling agent executes a call its reviewer flagged, a same-model against stronger-model
  reviewer comparison on this benchmark, or what a stronger model does with a handed-off
  decision.
- `report/build_report.py` writes `report/progress-report-draft1.docx`: scope changes since
  the proposal, related work (39 references), method, results, limits, next steps. Style per
  Shaan: each section opens with its claim in bold, first person, literature named in the
  argument. `report/TO_CHECK.md` lists the numbers quoted from other papers that still need
  checking against the PDFs.
- The scope paragraph (swarm to one agent, memory thread dropped, H1 and H4 dropped) changes
  the research question and needs Shaan's confirmation.

### December 3 (seventh pass): handoff run stopped by OpenAI credits

`configs/r2-mini-sonnet-handoff.yaml` stopped at 58 of 216 episodes (20 of 72 tasks) when
the OpenAI key ran out of credits. Spend $4.58 ($2.27 OpenAI, $2.31 Anthropic). Session total
$57.39. The config cap of $16 was not reached. Resume with `--resume`; the remaining 158
episodes need about $6.20 on the OpenAI key and $6.30 on the Anthropic key, which passes the
$60 session ceiling and needs approval.

- Partial, not a result: pass rate 0.707 on 58 episodes. Matched against no review +0.017
  (95% interval -0.167 to +0.190), against Sonnet review with feedback +0.069 (-0.050 to
  +0.196). 20 tasks cannot separate anything.
- 30 handoffs in 22 episodes: the supervisor held 21, replaced 6, approved 3.
- `scripts/inepisode.py` now reports the supervisor's rulings.

## Open items

1. Shaan rules on the 40 cases in `handoff/bench.html`; score with `scripts/handoff.py
   score`. Then run `configs/r2-mini-sonnet-handoff.yaml` against `r0-mini` and
   `r1-mini-sonnet` (needs about $13 and approval, it passes the $60 session ceiling).
2. Classify the failures that contain no wrong call (stopped early, wrong information given)
   and decide whether the reviewer should also read the agent's final message.
3. Hand-label a sample of the audit, the weaker agent first. `audit-manual.jsonl` was never
   committed.
4. Add the human as the step after the review.
5. Review with parts of the context removed, then a second reviewer with a different view.
6. Pilot 10 tasks of the tau2 banking domain.
7. Write the progress report.

### December 4 (eighth pass): meeting with Prof. Cohen and report draft 2

No model calls, no spend. Session total stays $57.39.

- Meeting feedback: state one clear research question and show it answered; define the setting
  and every count on every figure; give each experiment its question, setup, analysis and
  answer; a self-correction loop must be judged by whether the call it stops on is correct, and
  in how many rounds, not by whether a right call appeared along the way; compare token cost
  against the stronger model doing the whole task; self-consistency is enough as the uncertainty
  measure, and temperature is worth varying. Report due to him December 8.
- In the meeting the sampling threshold was described as 80%. The figures flag on any
  disagreement. Draft 2 reports both (table 3): at 7 or fewer of 10 agreeing, sampling flags 4
  of 19 errors on Haiku and 4 of 31 on the weaker agent.
- `report/build_report.py` now writes `report/progress-report-draft2.docx` in that structure.
  Draft 1 is in git history. The loop (Q7) and the cost comparison with the stronger model alone
  (Q8) are written as planned experiments: neither has been run.
- `meeting/build_dec4.py` (screenshare document) and `meeting/build_workbook.py`
  (`meeting/results-dec4.xlsx`, tables and charts by run) were added before the meeting.
