# Handoff: finish the midterm results, then set the direction past it

You are picking up Shaan Jain's undergraduate thesis (MIE498, University of Toronto, supervisor
Prof. Eldan Cohen). Work on branch `tau2-adapter`. Run this to completion without waiting for
check-ins; stop only for the items under "Ask Shaan".

## Goal

Two outcomes, in this order.

1. **Finish line for the progress report.** Every run the report depends on is complete,
   archived and reflected in the meeting document, with nothing resting on partial data.
2. **A direction for the thesis after the report.** A short, evidence-based recommendation on
   what the project still has to define and discover, what has to change in the architecture
   to scale from one agent to agent swarms, and which benchmarks to test next.

## Read first

- `HISTORY.md`: dated log of every meeting, run and finding, the session start-up steps, and
  the open items. `archive/INDEX.md`: every stored run and what it holds.
- The meeting document, Google Doc "MIE498: progress and plan (v2)", id
  `1MsIkcd77Us4p4yXSYSbKjUm6ptZXES4uVVF4kRkF4QE`. It is the current statement of the argument.
- The proposal, Google Doc "MIE498: Thesis Proposal to Prof Cohen", id
  `14lgfOO4toVMqPNUwf1aErPnhW6GOyHW_2yCj1QtQqdw`.
- Meetings with Prof. Cohen in Wispr Flow (search "Cohen"; Oct 9, Nov 6, Nov 20, and any
  newer one). Read the transcripts, not only the summaries. His guidance outranks this file.

## Where things stand

The thesis asks when an agent should hand a decision to someone else. On tau2-bench retail with
one agent (Claude Haiku 5.5), self-consistency over 10 samples does not flag the agent's
errors, because the errors are systematic: the agent repeats the same wrong call on every
sample. A reviewer that reads the policy, the conversation and the proposed call catches them
(7 of 8 with the same model, 8 of 8 with Sonnet 5.5), and showing the agent the reviewer's
concern fixes 83% of wrong-item-ID errors in fixed-state replays. All of this rests on 8 of
the agent's own errors on train and test, which is the main weakness.

## Part 1: finish line

Start with the steps in `HISTORY.md` under "Starting a session". Then:

1. **Confirm the keys work** (one small call each to Haiku 5.5, Sonnet 5.5 and gpt-4.1-mini).
   The Anthropic key was replaced on December 3; the old one had no credits.
2. **Finish the blocked Anthropic work on the target run**: Sonnet review
   (`scripts/review.py`, resumes from 37 of 317 actions) and the feedback replay
   (`scripts/intervene.py --intervention feedback`).
3. **Rerun the plain-agent baseline** (`configs/s0.yaml`, one sample, train). Its earlier
   output was lost and the report needs it. About $3.
4. **Rebuild the five-sample result** from the ten-sample runs by taking the first five
   proposals of each decision. Do not rerun episodes for this.
5. **Weaker agent (gpt-4.1-mini, `runs/mini/s3-n10-mini`)**: the run is complete at 144
   episodes, with OpenAI-model reviews and a provisional gpt-4.1 audit (see the December 3
   entry in `HISTORY.md`). Audit it with Sonnet 5.5, the same annotator as every other
   run; any `audit-gpt-4.1-*` file there is provisional and only useful for measuring
   agreement between annotators. Then review it (same model and a stronger model), score with
   `scripts/signals.py`, and run the control, verify and feedback replays.
6. **Run the review inside full episodes** on the weaker agent: the reviewer's concern goes
   back to the agent before the call executes. Measure pass rate, interruptions per episode
   and cost against the no-review baseline. This needs new code in the agent loop
   (`src/swarm_uncertainty/agent.py`, `orchestrator.py`), with tests.
7. **Update the meeting document in place** and regenerate figures with
   `meeting/nov27_figures.py` (extend it; do not hard-code numbers).
8. **Archive and log**: `uv run python scripts/archive.py`, add a dated entry to
   `HISTORY.md`, commit and push. Do this after every batch of runs, not only at the end.

## Part 2: direction past the midterm

Work from the stored data, not from this summary. Then answer, with evidence for each claim:

- **What the output shows.** Which claims hold on the weaker agent as well as on Haiku, which
  do not, and how large the uncertainty is on each number. Say plainly where a result is too
  thin to carry a conclusion.
- **What the project still has to define.** Prof. Cohen's October 9 point stands: in a team it
  is unclear whose uncertainty is measured and how it is defined over communication. Propose a
  definition the thesis can commit to, and say what it leaves out.
- **What it still has to discover.** The open empirical questions, ordered by how much each
  would change the thesis.
- **Architecture changes for swarms.** The current harness has an orchestrator with K workers
  but every result so far uses K = 1. Read `orchestrator.py`, `team.py` and
  `scripts/team.py`, and say concretely what has to change: where the reviewer sits, what
  each agent sees, how signals from several agents combine, and how the first-wrong-action
  labelling and fixed-state replay carry over. Prefer the smallest change that tests one
  question at a time.
- **Benchmarks to test next.** Retail and airline leave little headroom for a strong agent,
  and about 60% of labelled errors on retail are benchmark errors. Identify candidates with
  longer horizons, decomposable subtasks and cleaner labels, and check each against its
  current documentation or paper before recommending it. State what it would cost to adapt
  the harness to each.

Deliver this as a new section at the end of the meeting document, two pages at most, plus the
questions it raises for Prof. Cohen. Give a recommendation, not a survey.

## Rules that are easy to get wrong

- **Money.** Each config has a `spend_cap_usd`, counted per invocation. Do not raise a cap or
  resume past one without asking. Report spend per run.
- **Do not compare whole episodes to measure a small effect.** Two attempts at the same task
  disagree on pass or fail about 22% of the time. Use fixed-state replays, or enough episodes
  that the comparison has power, and say which.
- **Replays need a fresh control arm.** The run's own samples at a wrong decision are the ones
  that got it labelled wrong, so they understate how often a fresh sample is right.
- **Score against the agent's own errors**, using the audit. Report all-label results beside
  them when it matters.
- **Prompts for audits and reviews are fixed.** Do not tune them after reading results.
- **Never mock or estimate a result** to stand in for a run that could not finish. Say what is
  missing.

## The document

- Edit the existing Google Doc; do not create a new file for text changes. Images can only
  enter a doc at upload, so new figures mean uploading a new version: tell Shaan the link
  changed and which file is superseded.
- Body 12 pt, headings bold 14 pt, all EB Garamond. Read the full `revisionId`; do not
  truncate it.
- Figures: matplotlib, simple labelled bar charts, readable without the surrounding text.
- Writing: first person as Shaan, plain and short. State findings directly, with numbers. No
  filler, no metaphors, no sets of three for rhythm, at most one em dash per paragraph.

## Ask Shaan

- Whether he has `audit-manual.jsonl` or his hand-audit notes on his own machine; they were
  never committed and are the human check on the model annotator.
- Anything that needs more than about $60 in total across both keys.
- Any change to the research question itself.

## Done means

All eight Part 1 items are complete or reported as blocked with the reason; the archive and
`HISTORY.md` are pushed; the meeting document is current; and the Part 2 section is in the
document with a clear recommendation.
