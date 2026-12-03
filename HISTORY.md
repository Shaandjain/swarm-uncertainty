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

## Open items

1. Finish on the Anthropic key: `scripts/review.py runs/target/s3-target --model
   claude-sonnet-5-5`, then `scripts/intervene.py ... --intervention feedback` on the target
   run.
2. Weaker agent (gpt-4.1-mini): audit with the same annotator as the other runs (Sonnet 5.5),
   then `scripts/signals.py` and the replays.
3. Run the review inside full episodes; measure pass rate and interruptions.
4. Add the human as the step after the review.
5. Hand-label a sample of the audit.
6. Write the progress report.
