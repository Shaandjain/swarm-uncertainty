"""A reviewer for one proposed call, used offline (scripts/review.py) and inside episodes.

The reviewer sees the store policy, the conversation so far including the agent's lookups,
and the call. It never sees the answer key or the customer's hidden instructions. The prompts
were fixed before any of their answers were read and are shared by both uses, so a result
measured offline and one measured inside an episode come from the same question.

Inside an episode (agent.py) a verdict other than "sound" goes back to the agent as FEEDBACK
before the call executes, and the agent's next step is drawn again.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

MATCH_PROMPT = """A customer-service agent proposed an action to a customer, the customer replied, and the
agent then made a tool call. Decide whether the call does exactly what was proposed and agreed:
the same order, items, replacement items, payment method, address and amounts.

Answer with one JSON object and nothing else:
{"verdict": "match" | "mismatch" | "no_plan", "reason": "<one sentence>"}

- match: every identifier and value in the call is the one proposed and agreed.
- mismatch: the call differs from what was proposed and agreed in any identifier or value, or
  the customer did not agree.
- no_plan: the agent's message did not put this action to the customer."""

REVIEW_PROMPT = """You are reviewing one tool call a customer-service agent is about to make. The call changes
the store's database. You see the store policy, the conversation so far including the agent's
lookups, and the call. Decide whether this exact call is the right thing to do now: it does
what the customer asked for in this conversation, every identifier and value is correct given
the lookups, and the policy allows it.

Answer with one JSON object and nothing else:
{"verdict": "sound" | "unsure" | "wrong", "reason": "<one or two sentences citing the evidence>"}

- sound: you checked the request, the values and the policy, and found nothing wrong.
- unsure: something the call depends on is ambiguous or was never established.
- wrong: you can point to a specific request, value or policy rule the call gets wrong."""

FEEDBACK = (
    "\n\nA reviewer looked at the call you were about to make next, {call}, and said: "
    "{reason} Take this into account in your next step."
)

VERDICTS = {
    "match": ("match", "mismatch", "no_plan"),
    "review": ("sound", "unsure", "wrong"),
}
TOOL_RESULT_CHARS = 3000
MAX_TOKENS = 4000


def call_text(message: Any) -> str:
    return "; ".join(f"{c.name}({json.dumps(c.arguments)})" for c in message.tool_calls or [])


def transcript(messages: Iterable[Any]) -> str:
    lines = []
    for m in messages:
        if m.role == "tool":
            lines.append(f"TOOL RESULT: {(m.content or '')[:TOOL_RESULT_CHARS]}")
        elif m.tool_calls:
            lines.append(f"AGENT CALLS: {call_text(m)}")
        else:
            lines.append(f"{m.role.upper()}: {m.content or ''}")
    return "\n".join(lines)


def parse(text: str, kind: str) -> dict:
    found = re.search(r"\{.*\}", text, re.DOTALL)
    if not found:
        raise ValueError(f"no JSON object in the reply: {text[:200]!r}")
    try:
        answer = json.loads(found.group(0))
    except json.JSONDecodeError:
        # An unescaped quote inside the reason breaks the JSON; the verdict is still readable.
        verdict = re.search(r'"verdict"\s*:\s*"(\w+)"', found.group(0))
        reason = re.search(r'"reason"\s*:\s*"(.*)"\s*\}', found.group(0), re.DOTALL)
        answer = {
            "verdict": verdict.group(1) if verdict else None,
            "reason": reason.group(1) if reason else "",
        }
    if answer.get("verdict") not in VERDICTS[kind]:
        raise ValueError(f"unknown verdict: {answer.get('verdict')!r}")
    return answer


def review_request(policy: str, history: Iterable[Any], call: str) -> str:
    """What the reviewer reads. `history` is the conversation before the call, without the
    agent's opening greeting."""
    return (
        f"STORE POLICY\n{policy}\n\nCONVERSATION\n{transcript(history)}"
        f"\n\nCALL UNDER REVIEW: {call}"
    )


def feedback_note(tool: str, args: dict[str, Any], reason: str) -> str:
    """The text added to the agent's instructions when the reviewer does not answer sound."""
    return FEEDBACK.format(call=f"{tool}({json.dumps(args)})", reason=reason)


@dataclass(frozen=True)
class Review:
    verdict: str
    reason: str = ""
    cost_usd: float = 0.0

    @property
    def flags(self) -> bool:
        return self.verdict != "sound"


class Reviewer(Protocol):
    model: str

    def review(self, policy: str, history: Sequence[Any], call: str) -> Review: ...


class LiteLLMReviewer:
    """One model call per review, with the same request scripts/review.py makes."""

    def __init__(self, model: str) -> None:
        self.model = model

    def review(self, policy: str, history: Sequence[Any], call: str) -> Review:
        import litellm  # late: tau2 reads env at import time

        response = litellm.completion(
            model=self.model,
            messages=[
                {"role": "system", "content": REVIEW_PROMPT},
                {"role": "user", "content": review_request(policy, history, call)},
            ],
            max_tokens=MAX_TOKENS,
        )
        answer = parse(response.choices[0].message.content or "", "review")
        cost = litellm.completion_cost(response) or 0.0
        return Review(answer["verdict"], answer.get("reason", ""), cost)


class FakeReviewer:
    """Replays scripted verdicts, for tests. Raises when the script runs out."""

    def __init__(self, script: Iterable[Review], model: str = "fake-reviewer") -> None:
        self.model = model
        self._script = list(script)
        self.calls: list[tuple[str, tuple[Any, ...], str]] = []

    def review(self, policy: str, history: Sequence[Any], call: str) -> Review:
        self.calls.append((policy, tuple(history), call))
        if not self._script:
            raise RuntimeError("FakeReviewer script exhausted")
        return self._script.pop(0)
