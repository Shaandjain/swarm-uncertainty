"""The tau2 agent that routes decision points through the orchestrator.

Every turn is one ordinary model call, as in tau2's own LLMAgent. When that call proposes a
write or a transfer, the turn becomes a decision point: the orchestrator samples, clusters,
scores and may escalate, and the agent sends whichever proposal it chose. With one worker
and one sample, the agent's own call is the only sample, so the agent is tau2's plain agent.

With plan probing on, a plain reply is also checked: if the user answering "yes" would lead
to a write or transfer, the reply put an action to the user. N samples then write the reply
afresh, each hears "yes", and the call each makes next is its planned action. The plans are
scored and recorded as a "plan" decision, but the agent's own reply is what gets sent.

With asking on as well (s4), a plan whose samples disagree (U >= the threshold) is not put to
the user. The agent is shown the distinct plans its samples made and asked for one question
that decides between them, and that question is sent instead of the proposal.

With a reviewer, every write or transfer the agent is about to send is reviewed first. If the
reviewer does not answer "sound", the agent is shown the call and the reviewer's reason and
its next step is drawn again; that step is sent, whatever it is. This is one interruption.
The reviewer speaks once about a given call: if the agent makes the same call again later it
goes through, so the agent keeps the last word and an episode cannot loop.

With a supervisor as well, a call the reviewer flags is handed over instead (handoff.py). The
supervisor's ruling is carried out, so the agent does not keep the last word: an approved
call is sent, a replacement is sent in its place, and a held call is not sent at this step.
Every flagged call is handed over, the same one again included, up to `max_handoffs` in an
episode; after that the agent's calls go through.
"""

from __future__ import annotations

import json

from tau2.agent.llm_agent import LLMAgent, LLMAgentState
from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.environment.tool import Tool
from tau2.utils.utils import get_now

from swarm_uncertainty.actions import RESPOND_TOOL, TRANSFER_TOOLS, Proposal, proposal_from_message
from swarm_uncertainty.handoff import Case, Ruling, Supervisor, hold_note
from swarm_uncertainty.llm import DecisionPacket, Usage
from swarm_uncertainty.orchestrator import (
    Decision,
    Orchestrator,
    decision_type,
    write_tool_names,
)
from swarm_uncertainty.records import DecisionRecord, DecisionType
from swarm_uncertainty.review import Reviewer, call_text, feedback_note

CONFIRMATION = "Yes, please go ahead."
ASK_NOTE = (
    "Before your next reply, note: when this conversation was replayed, you went on to take "
    "different actions:\n{options}\nThese differ, so something the customer wants is not yet "
    "settled. Your next reply must be one short question to the customer, ending in a question "
    "mark, about the detail on which these actions differ. Do not confirm, describe or carry "
    "out any of them, and do not call a tool."
)


class SamplingAgent(LLMAgent[LLMAgentState]):
    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        llm: str,
        orchestrator: Orchestrator,
        *,
        task_id: str,
        trial: int,
        llm_args: dict | None = None,
        probe_plans: bool = False,
        ask_at_plan: bool = False,
        reviewer: Reviewer | None = None,
        supervisor: Supervisor | None = None,
        max_handoffs: int = 3,
    ) -> None:
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args)
        self.orchestrator = orchestrator
        self.write_tools = write_tool_names(tools)
        self.task_id = task_id
        self.trial = trial
        self.records: list[DecisionRecord] = []
        self.probe_plans = probe_plans
        self.ask_at_plan = ask_at_plan
        self._asks = 0
        self.reviewer = reviewer
        self.reviews = 0
        self.interruptions = 0
        self.review_cost_usd = 0.0
        self._fed_back: set[str] = set()
        self.supervisor = supervisor
        self.max_handoffs = max_handoffs
        self.handoffs = 0
        self.handoff_cost_usd = 0.0

    def _generate_next_message(self, message, state: LLMAgentState) -> AssistantMessage:
        first = super()._generate_next_message(message, state)
        kind = self._decision_type(first)
        if kind is None:
            if self.probe_plans and not first.tool_calls:
                history = state.system_messages + state.messages
                plan = self._probe_plan(first, history)
                if plan is not None and self._should_ask(plan):
                    return self._ask(first, state, plan)
            return first

        packet = self._packet(state.system_messages + state.messages)
        # With one worker and one sample, the agent's own call is sent unchanged, so the
        # baseline is exactly tau2's agent and every condition runs through the same code.
        given: list[Proposal] = []
        if self.orchestrator.n_samples == 1 and len(self.orchestrator.workers) == 1:
            given.append(proposal_from_message(first, self.write_tools, "w0"))
        decision = self.orchestrator.decide(
            packet, kind, task_id=self.task_id, trial=self.trial, given=given
        )
        self.records.append(decision.record)
        action = decision.action
        if self.reviewer is not None:
            action = self._review(action, state, decision.record)
        # tau2 orders the trajectory by timestamp, so stamp the chosen sample as sent now
        return action.message.model_copy(update={"timestamp": get_now()})

    def _review(self, action: Proposal, state: LLMAgentState, record: DecisionRecord) -> Proposal:
        """The step to send in place of `action`: `action` itself when the reviewer finds it
        sound, otherwise the agent's next step once it has read the reviewer's reason."""
        if action.tool not in self.write_tools | TRANSFER_TOOLS:
            return action  # the samples' majority was a reply or a lookup: nothing to review
        if self.supervisor is not None and self.handoffs >= self.max_handoffs:
            record.extra["review"] = {"verdict": "handoffs_used_up"}
            return action
        if action.key in self._fed_back:
            record.extra["review"] = {"verdict": "already_reviewed"}
            return action
        # state.messages starts with the agent's greeting, which the offline review leaves out
        review = self.reviewer.review(
            self.domain_policy, state.messages[1:], call_text(action.message)
        )
        self.reviews += 1
        self.review_cost_usd += review.cost_usd
        record.extra["review"] = {
            "model": self.reviewer.model,
            "verdict": review.verdict,
            "reason": review.reason,
            "cost_usd": review.cost_usd,
        }
        if not review.flags:
            return action
        self.interruptions += 1
        if self.supervisor is not None:
            return self._hand_over(action, state, record, review.reason)
        self._fed_back.add(action.key)
        note = feedback_note(action.tool, action.args, review.reason)
        system = [
            m.model_copy(update={"content": f"{m.content}{note}"}) for m in state.system_messages
        ]
        usage = Usage()
        revised = self._sample(system + state.messages, usage)
        self.orchestrator.usage.add(usage)
        record.cost_usd += usage.cost_usd
        record.extra["review"].update(
            reviewed_tool=action.tool,
            reviewed_args=action.args,
            revised_key=revised.key,
            kept=revised.key == action.key,
        )
        # The record's chosen action is the one that was sent, so labels follow what executed.
        record.chosen_tool, record.chosen_args = revised.tool, revised.args
        return revised

    def _hand_over(
        self, action: Proposal, state: LLMAgentState, record: DecisionRecord, reason: str
    ) -> Proposal:
        """The step the supervisor's ruling on `action` leads to."""
        case = Case(
            system=tuple(state.system_messages),
            messages=tuple(state.messages),
            tools=tuple(self.tools),
            write_tools=self.write_tools,
            tool=action.tool,
            args=action.args,
            reason=reason,
        )
        ruling = self.supervisor.rule(case)
        self.handoffs += 1
        self.handoff_cost_usd += ruling.cost_usd
        sent = self._carry_out(ruling, action, case, state, record)
        record.extra["handoff"] = {
            "supervisor": self.supervisor.name,
            "decision": ruling.decision,
            "note": ruling.note,
            "cost_usd": ruling.cost_usd,
            "seconds": ruling.seconds,
            "reviewed_tool": action.tool,
            "reviewed_args": action.args,
            "sent_key": sent.key,
        }
        record.chosen_tool, record.chosen_args = sent.tool, sent.args
        return sent

    def _carry_out(
        self,
        ruling: Ruling,
        action: Proposal,
        case: Case,
        state: LLMAgentState,
        record: DecisionRecord,
    ) -> Proposal:
        if ruling.message is not None:  # a model supervisor took the step itself
            return proposal_from_message(ruling.message, self.write_tools, "supervisor")
        if ruling.decision == "approve":
            return action
        if ruling.decision == "replace":
            call = ToolCall(id="handoff", name=ruling.tool, arguments=ruling.args)
            message = AssistantMessage(role="assistant", content=None, tool_calls=[call])
            return proposal_from_message(message, self.write_tools, "supervisor")
        note = hold_note(case, ruling.note)
        system = [
            m.model_copy(update={"content": f"{m.content}{note}"}) for m in state.system_messages
        ]
        usage = Usage()
        step = self._sample(system + state.messages, usage)
        if step.key == action.key:  # held means held: the agent may only reply at this step
            step = self._sample(system + state.messages, usage, tool_choice="none")
        self.orchestrator.usage.add(usage)
        record.cost_usd += usage.cost_usd
        return step

    def _packet(self, messages: list, tool_choice: str | None = None) -> DecisionPacket:
        return DecisionPacket(
            policy=self.domain_policy,
            conversation=(),
            messages=tuple(messages),
            tools=tuple(self.tools),
            write_tools=self.write_tools,
            tool_choice=tool_choice,
        )

    def _sample(self, messages: list, usage: Usage, tool_choice: str | None = None) -> Proposal:
        response = self.orchestrator.workers[0].propose(
            self._packet(messages, tool_choice),
            temperature=self.orchestrator.temperature,
            worker_id="w0",
        )
        usage.add(response.usage)
        return response.proposal

    def _after_yes(self, history: list, reply: AssistantMessage, usage: Usage) -> Proposal:
        """What the agent does once the user agrees to `reply`."""
        yes = UserMessage(role="user", content=CONFIRMATION)
        return self._sample([*history, reply, yes], usage)

    # The plan check exists because the action check comes too late. On the same 45
    # decisions, the samples disagreed on 16 while the agent was forming its plan, on 6 once
    # the plan was written, and on 3 at the action: writing the plan fixes it, and every
    # later sample repeats it.
    def _probe_plan(self, reply: AssistantMessage, history: list) -> Decision | None:
        usage = Usage()
        acting = self.write_tools | TRANSFER_TOOLS
        if self._after_yes(history, reply, usage).tool not in acting:
            self.orchestrator.usage.add(usage)
            return None
        plans = []
        for _ in range(self.orchestrator.n_samples):
            sample = self._sample(history, usage)
            if sample.tool == RESPOND_TOOL:
                sample = self._after_yes(history, sample.message, usage)
            plans.append(sample)
        decision = self.orchestrator.decide(
            self._packet(history),
            "plan",
            task_id=self.task_id,
            trial=self.trial,
            given=plans,
            shadow=True,
        )
        self.orchestrator.usage.add(usage)
        record = decision.record
        record.tokens_in, record.tokens_out = usage.tokens_in, usage.tokens_out
        record.cost_usd = usage.cost_usd
        self.records.append(record)
        return decision

    def _should_ask(self, plan: Decision) -> bool:
        return (
            self.ask_at_plan
            and plan.pooled_uncertainty >= self.orchestrator.threshold
            and self._asks < self.orchestrator.max_escalations
        )

    def _ask(
        self, reply: AssistantMessage, state: LLMAgentState, plan: Decision
    ) -> AssistantMessage:
        """One question that decides between the plans, sent in place of `reply`. If the model
        calls a tool instead of asking, `reply` is sent as before."""
        options = "\n".join(
            f"- {c.example.tool}({json.dumps(c.example.args, sort_keys=True)}): "
            f"{c.size} of {sum(x.size for x in plan.clusters)} replays"
            for c in plan.clusters
        )
        note = ASK_NOTE.format(options=options)
        system = [
            m.model_copy(update={"content": f"{m.content}\n\n{note}"})
            for m in state.system_messages
        ]
        usage = Usage()
        question = self._sample(system + state.messages, usage, tool_choice="none")
        self.orchestrator.usage.add(usage)
        record = plan.record
        record.tokens_in += usage.tokens_in
        record.tokens_out += usage.tokens_out
        record.cost_usd += usage.cost_usd
        if question.tool != RESPOND_TOOL or not question.message.content:
            record.extra["asked"] = None
            return reply
        self._asks += 1
        record.extra["asked"] = question.message.content
        return question.message.model_copy(update={"timestamp": get_now()})

    def _decision_type(self, message: AssistantMessage) -> DecisionType | None:
        kinds = [decision_type(c.name, self.write_tools) for c in message.tool_calls or []]
        if "write" in kinds:
            return "write"
        if "transfer" in kinds:
            return "transfer"
        return None
