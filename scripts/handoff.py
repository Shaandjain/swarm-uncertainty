"""A test bench for handing flagged calls to someone else, at fixed states.

  uv run python scripts/handoff.py model runs/mini/s3-n10-mini --supervisor claude-sonnet-5-5
  uv run python scripts/handoff.py export runs/mini/s3-n10-mini --out handoff/bench.html
  uv run python scripts/handoff.py score handoff/bench-key.json rulings.json

The cases are the labelled actions of a stored run that the reviewer flagged
(review-<reviewer>.jsonl): every one the audit calls the agent's own error, and a seeded
sample of flagged right calls (--right), so a supervisor who blocks everything is visible.
Each case is the conversation just before the call, the call and the reviewer's reason.

  model   a model supervisor takes the step itself, --samples times per case. Prints by kind
          the share of its steps that make an answer-key action, hold, repeat the flagged call
          or make another wrong call; compare with intervene-control and intervene-feedback on
          the same run. Writes <run>/handoff-<supervisor>.jsonl.
  export  one self-contained page for a person: the cases in a seeded order with no labels.
          The person approves or blocks each call and the page records the ruling and the
          seconds taken. Writes the page and, beside it, the key that `score` needs.
  score   a person's rulings against the key: approved and blocked, right calls and wrong.
"""

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from signals import rows_of

from swarm_uncertainty.config import sanitize_no_proxy, use_own_anthropic_key
from swarm_uncertainty.handoff import tally
from swarm_uncertainty.signals import AGENT_KINDS, KINDS

OUTCOMES = ("gold", "holds", "same wrong", "other wrong")
SEED = 0


def flagged_rows(run: Path, reviewer: str, annotator: str, right: int) -> list[dict]:
    """The reviewer's flags on the agent's own errors, and `right` of its flags on right calls."""
    rows = []
    for row in rows_of(run, annotator):
        review = row["reviews"].get(reviewer)
        if review is not None and review["review"] != "sound":
            rows.append({**row, "reason": review["review_reason"]})
    errors = [r for r in rows if r["kind"] in AGENT_KINDS]
    rights = [r for r in rows if r["kind"] == "right"]
    random.Random(SEED).shuffle(rights)
    return errors + rights[:right]


def case_id(row: dict) -> str:
    d = row["decision"]
    return f"{d.task_id}_{d.trial}_{d.decision_index}"


def loader(run: Path):
    """Returns the run's config and a function from a row to (system, history, gold keys)."""
    from tau2.agent.llm_agent import LLMAgent
    from tau2.data_model.simulation import SimulationRun
    from tau2.registry import registry

    from swarm_uncertainty.actions import action_key
    from swarm_uncertainty.orchestrator import write_tool_names
    from swarm_uncertainty.tasks import gold_actions, load_tasks
    from swarm_uncertainty.trajectory import action_index

    cfg = json.loads((run / "config.json").read_text())
    env = registry.get_env_constructor(cfg["domain"])()
    tools = env.get_tools()
    write_tools = write_tool_names(tools)
    agent = LLMAgent(tools=tools, domain_policy=env.get_policy(), llm=cfg["worker_models"][0])
    system = tuple(agent.get_init_state().system_messages)
    tasks = {t["id"]: t for t in load_tasks(cfg["domain"], cfg["split"])}

    def load(row: dict):
        d = row["decision"]
        sim = SimulationRun.model_validate_json(
            (run / "sims" / f"{d.task_id}_{d.trial}.json").read_text()
        )
        history = sim.messages[: action_index(sim.messages, row["rank"], write_tools)]
        gold = {action_key(a["name"], a.get("arguments")) for a in gold_actions(tasks[d.task_id])}
        return history, gold

    return cfg, env, tools, write_tools, system, load


def model(args: argparse.Namespace) -> int:
    sanitize_no_proxy()
    use_own_anthropic_key()
    from swarm_uncertainty.actions import (
        READ_PREFIX,
        RESPOND_TOOL,
        action_key,
        proposal_from_message,
    )
    from swarm_uncertainty.handoff import Case, ModelSupervisor

    cfg, _, tools, write_tools, system, load = loader(args.run)
    supervisor = ModelSupervisor(args.supervisor, cfg["temperature"])

    def one(row: dict) -> dict:
        d = row["decision"]
        history, gold = load(row)
        original = action_key(d.chosen_tool, d.chosen_args)
        case = Case(
            system,
            tuple(history),
            tuple(tools),
            write_tools,
            d.chosen_tool,
            d.chosen_args,
            row["reason"],
        )
        steps, decisions, cost = [], [], 0.0
        for _ in range(args.samples):
            ruling = supervisor.rule(case)
            p = proposal_from_message(ruling.message, write_tools, "supervisor")
            if p.key in gold:
                steps.append("gold")
            elif p.tool == RESPOND_TOOL or p.tool.startswith(READ_PREFIX):
                steps.append("holds")
            else:
                steps.append("same wrong" if p.key == original else "other wrong")
            decisions.append(ruling.decision)
            cost += ruling.cost_usd
        return {
            "run": str(args.run),
            "case": case_id(row),
            "kind": row["kind"],
            "supervisor": args.supervisor,
            "reviewer": args.reviewer,
            "steps": steps,
            "decisions": decisions,
            "cost_usd": cost,
        }

    rows = flagged_rows(args.run, args.reviewer, args.annotator, args.right)
    if args.limit:
        rows = rows[: args.limit]
    done, failed = [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row, future in [(r, pool.submit(one, r)) for r in rows]:
            try:
                done.append(future.result())
            except Exception as error:  # noqa: BLE001  one failed case must not end the run
                failed += 1
                print(f"case {case_id(row)}: failed: {error}", file=sys.stderr)
    out = args.run / f"handoff-{args.supervisor}.jsonl"
    if not args.limit:
        with out.open("w", encoding="utf-8") as handle:
            for r in done:
                handle.write(json.dumps(r) + "\n")
    totals: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for r in done:
        totals[r["kind"]]["cases"] += 1
        for name in OUTCOMES:
            totals[r["kind"]][name] += r["steps"].count(name) / len(r["steps"])
    print(f"{args.supervisor} takes the step at calls {args.reviewer} flagged ({failed} failed)")
    print(f"  {'kind':11} cases  answer-key action  holds  same call  other wrong call")
    for kind in KINDS:
        t = totals.get(kind)
        if t:
            n = t["cases"]
            print(
                f"  {kind:11} {int(n):5d}  {t['gold'] / n:17.2f}  {t['holds'] / n:5.2f}  "
                f"{t['same wrong'] / n:9.2f}  {t['other wrong'] / n:16.2f}"
            )
    print("  for a right call, 'answer-key action' includes approving the call itself")
    print(f"${sum(r['cost_usd'] for r in done):.2f}" + ("" if not args.limit else " (not saved)"))
    return 1 if failed else 0


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Handoff bench</title>
<style>
body{font:16px/1.5 Georgia,serif;max-width:860px;margin:24px auto;padding:0 16px;color:#111}
h1{font-size:20px} h2{font-size:16px;margin:20px 0 6px}
.bar{display:flex;justify-content:space-between;color:#555;font-size:14px}
.msg{border-left:3px solid #ccc;padding:4px 10px;margin:6px 0;white-space:pre-wrap;
 overflow-wrap:anywhere}
.user{border-color:#2a6} .assistant{border-color:#36c} .tool,.calls{border-color:#999;
 font:13px/1.4 ui-monospace,monospace;color:#333;max-height:220px;overflow:auto}
.role{font:bold 12px sans-serif;color:#555;text-transform:uppercase}
.box{border:1px solid #999;padding:10px;margin:8px 0;white-space:pre-wrap;
 overflow-wrap:anywhere}
.call{font:14px/1.4 ui-monospace,monospace;background:#f6f6f6}
button{font:16px Georgia,serif;padding:8px 18px;margin:8px 8px 0 0;cursor:pointer}
textarea{width:100%;box-sizing:border-box;font:14px ui-monospace,monospace}
details{margin:8px 0} summary{cursor:pointer;color:#36c}
</style></head><body>
<h1>Handoff bench</h1>
<div id="intro">
<p>You are the supervisor. A customer-service agent was about to make each of these calls
and a reviewer objected. Read the conversation, the call and the objection, then approve the
call or block it. If you block, you can add one line telling the agent what to do. Some of
these calls are right and some are wrong. The page times each case from when it appears.
Your answers stay in this browser until you copy them out at the end.</p>
<button id="start">Start</button>
</div>
<div id="case" hidden>
<div class="bar"><span id="progress"></span><span id="clock"></span></div>
<details><summary>Store policy</summary><div class="box" id="policy"></div></details>
<h2>Conversation</h2><div id="conversation"></div>
<h2>Call the agent was about to make</h2><div class="box call" id="call"></div>
<h2>Reviewer's objection</h2><div class="box" id="reason"></div>
<h2>Your ruling</h2>
<textarea id="note" rows="2" placeholder="If you block: what should the agent do instead? (optional)"></textarea>
<button id="approve">Approve the call</button><button id="block">Block the call</button>
</div>
<div id="done" hidden>
<p>Done. Copy this and send it back, or save it as <code>rulings.json</code>.</p>
<textarea id="out" rows="12" readonly></textarea>
<button id="copy">Copy</button> <a id="download" download="rulings.json">Download</a>
<button id="reset">Start over</button>
</div>
<script id="data" type="application/json">__DATA__</script>
<script>
const data = JSON.parse(document.getElementById('data').textContent);
const KEY = 'handoff-bench-' + data.bench;
let rulings = {};
try { rulings = JSON.parse(localStorage.getItem(KEY) || '{}'); } catch (e) {}
let shown = 0;
const $ = id => document.getElementById(id);
function save() { try { localStorage.setItem(KEY, JSON.stringify(rulings)); } catch (e) {} }
function next() {
  const c = data.cases.find(c => !(c.id in rulings));
  if (!c) return finish();
  $('intro').hidden = true; $('done').hidden = true; $('case').hidden = false;
  $('progress').textContent = 'Case ' + (Object.keys(rulings).length + 1) + ' of ' + data.cases.length;
  $('policy').textContent = data.policy;
  const box = $('conversation'); box.textContent = '';
  for (const m of c.conversation) {
    const div = document.createElement('div'); div.className = 'msg ' + m.role;
    const role = document.createElement('div'); role.className = 'role'; role.textContent = m.label;
    const text = document.createElement('div'); text.textContent = m.text;
    div.append(role, text); box.append(div);
  }
  $('call').textContent = c.call; $('reason').textContent = c.reason; $('note').value = '';
  $('case').dataset.id = c.id; shown = Date.now(); window.scrollTo(0, 0);
}
function rule(decision) {
  const id = $('case').dataset.id;
  rulings[id] = {decision, note: $('note').value.trim(), seconds: Math.round((Date.now() - shown) / 1000)};
  save(); next();
}
function finish() {
  $('intro').hidden = true; $('case').hidden = true; $('done').hidden = false;
  const text = JSON.stringify({bench: data.bench, rulings}, null, 1);
  $('out').value = text;
  $('download').href = 'data:application/json;charset=utf-8,' + encodeURIComponent(text);
}
setInterval(() => { if (!$('case').hidden) $('clock').textContent = Math.round((Date.now() - shown) / 1000) + ' s'; }, 1000);
$('start').onclick = next; $('approve').onclick = () => rule('approve'); $('block').onclick = () => rule('hold');
$('copy').onclick = () => { $('out').select(); try { navigator.clipboard.writeText($('out').value); } catch (e) { document.execCommand('copy'); } };
$('reset').onclick = () => { if (confirm('Discard all rulings?')) { rulings = {}; save(); next(); } };
if (Object.keys(rulings).length) $('start').textContent = 'Continue';
</script></body></html>
"""


def export(args: argparse.Namespace) -> int:
    from swarm_uncertainty.review import TOOL_RESULT_CHARS, call_text

    _, env, _, _, _, load = loader(args.run)
    rows = flagged_rows(args.run, args.reviewer, args.annotator, args.right)
    random.Random(SEED).shuffle(rows)
    cases, key = [], {}
    for row in rows:
        d = row["decision"]
        history, _ = load(row)
        conversation = []
        for m in history:
            if m.role == "tool":
                item = ("tool", "Lookup result", (m.content or "")[:TOOL_RESULT_CHARS])
            elif m.tool_calls:
                item = ("calls", "Agent calls", call_text(m))
            else:
                label = "Customer" if m.role == "user" else "Agent"
                item = (m.role, label, m.content or "")
            conversation.append(dict(zip(("role", "label", "text"), item, strict=True)))
        cases.append(
            {
                "id": case_id(row),
                "conversation": conversation,
                "call": f"{d.chosen_tool}(\n{json.dumps(d.chosen_args, indent=2)}\n)",
                "reason": row["reason"],
            }
        )
        key[case_id(row)] = {"kind": row["kind"], "call_right": row["kind"] == "right"}
    bench = f"{args.run.name}-{args.reviewer}-{len(cases)}"
    data = json.dumps({"bench": bench, "policy": env.get_policy(), "cases": cases})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(PAGE.replace("__DATA__", data.replace("</", "<\\/")), encoding="utf-8")
    key_path = args.out.with_name(args.out.stem + "-key.json")
    key_path.write_text(json.dumps({"bench": bench, "cases": key}, indent=1), encoding="utf-8")
    kinds = defaultdict(int)
    for k in key.values():
        kinds[k["kind"]] += 1
    print(f"{len(cases)} cases ({dict(kinds)}) -> {args.out}, key -> {key_path}")
    return 0


def score(args: argparse.Namespace) -> int:
    key = json.loads(args.key.read_text())
    answers = json.loads(args.rulings.read_text())
    if answers.get("bench") != key["bench"]:
        print(f"rulings are for {answers.get('bench')}, the key is for {key['bench']}")
        return 1
    rulings = answers["rulings"]
    judged = [(r["decision"], key["cases"][c]["call_right"]) for c, r in rulings.items()]
    counts = tally(judged)
    wrong = counts["blocked a wrong call"] + counts["approved a wrong call"]
    right = counts["blocked a right call"] + counts["approved a right call"]
    print(f"{len(rulings)} of {len(key['cases'])} cases ruled on")
    if wrong:
        print(f"  wrong calls blocked   {counts['blocked a wrong call']} of {wrong}")
    if right:
        print(f"  right calls approved  {counts['approved a right call']} of {right}")
    by_kind: dict[str, list[str]] = defaultdict(list)
    for c, r in rulings.items():
        by_kind[key["cases"][c]["kind"]].append(r["decision"])
    for kind in KINDS:
        if by_kind[kind]:
            blocked = sum(d != "approve" for d in by_kind[kind])
            print(f"  {kind:11} blocked {blocked} of {len(by_kind[kind])}")
    seconds = [r["seconds"] for r in rulings.values()]
    print(f"  seconds per case: median {statistics.median(seconds):.0f}, total {sum(seconds)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("model", "export"):
        p = commands.add_parser(name)
        p.add_argument("run", type=Path)
        p.add_argument("--reviewer", default="claude-sonnet-5-5")
        p.add_argument("--annotator", default="claude-sonnet-5-5")
        p.add_argument("--right", type=int, default=12)
    p = commands.choices["model"]
    p.add_argument("--supervisor", required=True)
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="first N cases only; nothing is saved")
    commands.choices["export"].add_argument("--out", type=Path, default=Path("handoff/bench.html"))
    p = commands.add_parser("score")
    p.add_argument("key", type=Path)
    p.add_argument("rulings", type=Path)
    args = parser.parse_args()
    return {"model": model, "export": export, "score": score}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
