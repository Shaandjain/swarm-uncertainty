import os
from pathlib import Path

import pytest

RETAIL = Path(os.environ.get("TAU2_DATA_DIR", "data")) / "tau2/domains/retail/db.json"
pytestmark = pytest.mark.skipif(not RETAIL.exists(), reason="tau2 retail data not present")

if RETAIL.exists():
    from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
    from tau2.registry import registry

    from swarm_uncertainty.actions import RESPOND_TOOL, proposal_from_message
    from swarm_uncertainty.agent import SamplingAgent
    from swarm_uncertainty.llm import FakeLLM
    from swarm_uncertainty.orchestrator import Orchestrator, write_tool_names
    from swarm_uncertainty.review import FakeReviewer, Review


def call(name, **args):
    return AssistantMessage(
        role="assistant", content=None, tool_calls=[ToolCall(id=name, name=name, arguments=args)]
    )


def reply(text):
    return AssistantMessage(role="assistant", content=text)


CANCEL = {"order_id": "#W1", "reason": "no longer needed"}


@pytest.fixture
def env():
    return registry.get_env_constructor("retail")()


def agent_with(env, monkeypatch, first, samples, probe_plans=False, ask_at_plan=False, **orch):
    monkeypatch.setattr("tau2.agent.llm_agent.generate", lambda **_: first)
    writes = write_tool_names(env.get_tools())
    worker = FakeLLM([proposal_from_message(m, writes, "w0") for m in samples])
    orchestrator = Orchestrator([worker], **{"threshold": 0.5, **orch})
    agent = SamplingAgent(
        env.get_tools(),
        env.get_policy(),
        "fake",
        orchestrator,
        task_id="t",
        trial=0,
        probe_plans=probe_plans,
        ask_at_plan=ask_at_plan,
    )
    return agent, worker


def step(agent):
    state = agent.get_init_state()
    return agent.generate_next_message(UserMessage(role="user", content="cancel it"), state)[0]


class TestProposalFromMessage:
    def test_reply_read_and_write(self, env):
        writes = frozenset({"cancel_pending_order"})
        assert proposal_from_message(reply("hi"), writes, "w0").key.startswith(RESPOND_TOOL)
        assert (
            proposal_from_message(reply("a"), writes, "w0").key
            == proposal_from_message(reply("b"), writes, "w0").key
        )
        read = proposal_from_message(call("get_order_details", order_id="#W1"), writes, "w0")
        assert read.tool == "read:get_order_details" and read.args == {}
        write = proposal_from_message(call("cancel_pending_order", **CANCEL), writes, "w0")
        assert write.tool == "cancel_pending_order" and write.args == CANCEL


class TestSamplingAgent:
    def test_reads_and_replies_skip_the_orchestrator(self, env, monkeypatch):
        agent, worker = agent_with(env, monkeypatch, reply("which order?"), [], n_samples=5)
        assert step(agent).content == "which order?"
        assert agent.records == [] and worker.calls == []

    def test_n1_uses_the_agents_own_call(self, env, monkeypatch):
        first = call("cancel_pending_order", **CANCEL)
        agent, worker = agent_with(env, monkeypatch, first, [], n_samples=1)
        assert step(agent).tool_calls == first.tool_calls
        assert worker.calls == []
        assert agent.records[0].pooled_uncertainty == 0.0

    def test_write_is_sampled_and_majority_sent(self, env, monkeypatch):
        first = call("cancel_pending_order", **CANCEL)
        ask = reply("Can you confirm you want to cancel #W1?")
        samples = [ask, ask, ask, first, first]
        agent, worker = agent_with(env, monkeypatch, first, samples, n_samples=5)
        sent = step(agent)
        assert len(worker.calls) == 5
        assert sent.content == ask.content and not sent.tool_calls
        record = agent.records[0]
        assert record.decision_type == "write"
        assert record.chosen_tool == RESPOND_TOOL
        assert record.pooled_uncertainty == pytest.approx(0.4)


class TestPlanProbe:
    def test_reply_that_leads_to_a_write_is_scored_but_sent_as_is(self, env, monkeypatch):
        plan = reply("I'll cancel #W1 because you no longer need it. Shall I go ahead?")
        cancel = call("cancel_pending_order", **CANCEL)
        other = call("cancel_pending_order", order_id="#W2", reason="no longer needed")
        # gate, then four samples that reply and act after the yes, then one that acts at once
        script = [cancel] + [plan, cancel] * 3 + [plan, other] + [cancel]
        agent, worker = agent_with(env, monkeypatch, plan, script, probe_plans=True, n_samples=5)
        assert step(agent).content == plan.content
        assert len(worker.calls) == 10
        assert worker.calls[0][0].messages[-1].content == "Yes, please go ahead."
        record = agent.records[0]
        assert record.decision_type == "plan" and not record.escalated
        assert record.cluster_sizes == [4, 1]
        assert record.pooled_uncertainty == pytest.approx(0.2)

    def test_reply_that_leads_nowhere_is_not_a_plan(self, env, monkeypatch):
        ask = reply("Which order?")
        agent, worker = agent_with(env, monkeypatch, ask, [ask], probe_plans=True, n_samples=5)
        assert step(agent).content == ask.content
        assert len(worker.calls) == 1 and agent.records == []

    def test_off_by_default(self, env, monkeypatch):
        ask = reply("Shall I cancel #W1?")
        agent, worker = agent_with(env, monkeypatch, ask, [], n_samples=5)
        step(agent)
        assert worker.calls == [] and agent.records == []


class TestAskAtPlan:
    PLAN = reply("I'll cancel #W1 because you no longer need it. Shall I go ahead?")
    CANCEL = call("cancel_pending_order", **CANCEL)
    OTHER = call("cancel_pending_order", order_id="#W2", reason="no longer needed")
    # gate, then five samples that each reply and act after the yes: 3 cancel #W1, 2 cancel #W2
    SPLIT = (CANCEL, *[PLAN, CANCEL] * 3, *[PLAN, OTHER] * 2)

    def run(self, env, monkeypatch, script, **orch):
        return agent_with(
            env,
            monkeypatch,
            self.PLAN,
            script,
            probe_plans=True,
            ask_at_plan=True,
            **{"n_samples": 5, "threshold": 0.4, **orch},
        )

    def test_disagreement_sends_a_question_instead(self, env, monkeypatch):
        question = reply("Is it order #W1 or #W2 you want cancelled?")
        agent, worker = self.run(env, monkeypatch, [*self.SPLIT, question])
        assert step(agent).content == question.content
        record = agent.records[0]
        assert record.pooled_uncertainty == pytest.approx(0.4)
        assert record.extra["asked"] == question.content
        assert worker.calls[-1][0].tool_choice == "none"
        assert all(c[0].tool_choice is None for c in worker.calls[:-1])
        system = worker.calls[-1][0].messages[0].content
        assert "#W1" in system and "#W2" in system and "3 of 5" in system

    def test_agreement_sends_the_proposal(self, env, monkeypatch):
        script = [self.CANCEL, *[self.PLAN, self.CANCEL] * 4, self.PLAN, self.OTHER]
        agent, worker = self.run(env, monkeypatch, script)
        assert step(agent).content == self.PLAN.content
        assert len(worker.calls) == 11 and "asked" not in agent.records[0].extra

    def test_tool_call_instead_of_a_question_falls_back(self, env, monkeypatch):
        agent, _ = self.run(env, monkeypatch, [*self.SPLIT, self.CANCEL])
        assert step(agent).content == self.PLAN.content
        assert agent.records[0].extra["asked"] is None

    def test_asks_at_most_the_escalation_limit(self, env, monkeypatch):
        agent, worker = self.run(env, monkeypatch, list(self.SPLIT), max_escalations_per_task=0)
        assert step(agent).content == self.PLAN.content
        assert len(worker.calls) == 11


class TestReviewInEpisode:
    CANCEL = call("cancel_pending_order", **CANCEL)
    OTHER = call("cancel_pending_order", order_id="#W2", reason="no longer needed")
    CONCERN = "The customer asked about #W2, not #W1."

    def run(self, env, monkeypatch, first, samples, verdicts, **orch):
        agent, worker = agent_with(env, monkeypatch, first, samples, **{"n_samples": 1, **orch})
        agent.reviewer = FakeReviewer(verdicts)
        return agent, worker

    def test_sound_call_is_sent_unchanged(self, env, monkeypatch):
        agent, worker = self.run(env, monkeypatch, self.CANCEL, [], [Review("sound", cost_usd=0.5)])
        assert step(agent).tool_calls == self.CANCEL.tool_calls
        assert worker.calls == []
        assert (agent.reviews, agent.interruptions, agent.review_cost_usd) == (1, 0, 0.5)
        assert agent.records[0].extra["review"]["verdict"] == "sound"

    def test_reviewer_sees_policy_conversation_and_call_but_not_the_greeting(
        self, env, monkeypatch
    ):
        agent, _ = self.run(env, monkeypatch, self.CANCEL, [], [Review("sound")])
        state = agent.get_init_state([reply("Hi! How can I help you today?")])
        agent.generate_next_message(UserMessage(role="user", content="cancel it"), state)
        policy, history, reviewed = agent.reviewer.calls[0]
        assert policy == env.get_policy()
        assert [m.content for m in history] == ["cancel it"]
        assert reviewed == 'cancel_pending_order({"order_id": "#W1", "reason": "no longer needed"})'

    def test_concern_goes_back_to_the_agent_and_its_next_step_is_sent(self, env, monkeypatch):
        agent, worker = self.run(
            env, monkeypatch, self.CANCEL, [self.OTHER], [Review("wrong", self.CONCERN)]
        )
        assert step(agent).tool_calls == self.OTHER.tool_calls
        system = worker.calls[0][0].messages[0].content
        assert self.CONCERN in system and '"order_id": "#W1"' in system
        record = agent.records[0]
        assert record.chosen_args["order_id"] == "#W2"
        assert record.extra["review"]["reviewed_args"]["order_id"] == "#W1"
        assert record.extra["review"]["kept"] is False
        assert (agent.reviews, agent.interruptions) == (1, 1)

    def test_unsure_also_interrupts_and_the_agent_may_hold(self, env, monkeypatch):
        ask = reply("Is it #W1 or #W2?")
        agent, _ = self.run(env, monkeypatch, self.CANCEL, [ask], [Review("unsure", "ambiguous")])
        assert step(agent).content == ask.content
        assert agent.records[0].chosen_tool == RESPOND_TOOL
        assert agent.interruptions == 1

    def test_the_same_call_is_not_reviewed_twice(self, env, monkeypatch):
        ask = reply("Is it #W1 or #W2?")
        agent, _ = self.run(env, monkeypatch, self.CANCEL, [ask], [Review("wrong", self.CONCERN)])
        state = agent.get_init_state()
        agent.generate_next_message(UserMessage(role="user", content="cancel it"), state)
        sent, _ = agent.generate_next_message(UserMessage(role="user", content="#W1"), state)
        assert sent.tool_calls == self.CANCEL.tool_calls
        assert agent.records[1].extra["review"] == {"verdict": "already_reviewed"}
        assert (agent.reviews, agent.interruptions) == (1, 1)

    def test_a_majority_reply_is_not_reviewed(self, env, monkeypatch):
        ask = reply("Can you confirm?")
        agent, _ = self.run(env, monkeypatch, self.CANCEL, [ask] * 3, [], n_samples=3)
        assert step(agent).content == ask.content
        assert agent.reviews == 0 and "review" not in agent.records[0].extra

    def test_no_reviewer_by_default(self, env, monkeypatch):
        agent, _ = agent_with(env, monkeypatch, self.CANCEL, [], n_samples=1)
        step(agent)
        assert agent.reviewer is None and "review" not in agent.records[0].extra


class TestHandoff:
    CANCEL = call("cancel_pending_order", **CANCEL)
    OTHER = call("cancel_pending_order", order_id="#W2", reason="no longer needed")
    CONCERN = "The customer asked about #W2, not #W1."

    def run(self, env, monkeypatch, samples, rulings, verdicts=None, **kwargs):
        from swarm_uncertainty.handoff import FakeSupervisor

        agent, worker = agent_with(env, monkeypatch, self.CANCEL, samples, n_samples=1)
        agent.reviewer = FakeReviewer(verdicts or [Review("wrong", self.CONCERN)])
        agent.supervisor = FakeSupervisor(rulings)
        for name, value in kwargs.items():
            setattr(agent, name, value)
        return agent, worker

    def test_a_sound_call_is_not_handed_over(self, env, monkeypatch):
        agent, _ = self.run(env, monkeypatch, [], [], verdicts=[Review("sound")])
        assert step(agent).tool_calls == self.CANCEL.tool_calls
        assert agent.handoffs == 0 and "handoff" not in agent.records[0].extra

    def test_supervisor_sees_the_call_the_reason_and_the_agents_context(self, env, monkeypatch):
        from swarm_uncertainty.handoff import Ruling

        agent, _ = self.run(env, monkeypatch, [], [Ruling("approve")])
        step(agent)
        case = agent.supervisor.cases[0]
        assert (case.tool, case.args, case.reason) == ("cancel_pending_order", CANCEL, self.CONCERN)
        assert case.system[0].content == agent.get_init_state().system_messages[0].content
        assert case.messages[-1].content == "cancel it"

    def test_approved_call_is_sent_without_asking_the_agent_again(self, env, monkeypatch):
        from swarm_uncertainty.handoff import Ruling

        agent, worker = self.run(env, monkeypatch, [], [Ruling("approve", cost_usd=0.25)])
        assert step(agent).tool_calls == self.CANCEL.tool_calls
        assert worker.calls == []
        assert (agent.handoffs, agent.handoff_cost_usd) == (1, 0.25)
        assert agent.records[0].extra["handoff"]["decision"] == "approve"

    def test_replacement_is_sent_in_place_of_the_call(self, env, monkeypatch):
        from swarm_uncertainty.handoff import Ruling

        ruling = Ruling("replace", "cancel_pending_order", self.OTHER.tool_calls[0].arguments)
        agent, worker = self.run(env, monkeypatch, [], [ruling])
        sent = step(agent)
        assert sent.tool_calls[0].arguments["order_id"] == "#W2"
        assert worker.calls == []
        record = agent.records[0]
        assert record.chosen_args["order_id"] == "#W2"
        assert record.extra["handoff"]["reviewed_args"]["order_id"] == "#W1"

    def test_held_call_goes_back_to_the_agent_with_the_instruction(self, env, monkeypatch):
        from swarm_uncertainty.handoff import Ruling

        ask = reply("Is it #W1 or #W2?")
        agent, worker = self.run(env, monkeypatch, [ask], [Ruling("hold", note="Ask which order.")])
        assert step(agent).content == ask.content
        system = worker.calls[0][0].messages[0].content
        assert "Ask which order." in system and "blocked" in system
        assert agent.records[0].chosen_tool == RESPOND_TOOL

    def test_agent_cannot_make_a_held_call_at_that_step(self, env, monkeypatch):
        from swarm_uncertainty.handoff import Ruling

        ask = reply("Is it #W1 or #W2?")
        agent, worker = self.run(env, monkeypatch, [self.CANCEL, ask], [Ruling("hold")])
        assert step(agent).content == ask.content
        assert worker.calls[1][0].tool_choice == "none"

    def test_a_model_supervisors_own_step_is_sent(self, env, monkeypatch):
        from swarm_uncertainty.handoff import Case, ruling_from_step

        writes = write_tool_names(env.get_tools())
        case = Case((), (), (), writes, "cancel_pending_order", CANCEL, self.CONCERN)
        assert ruling_from_step(case, self.CANCEL).decision == "approve"
        assert ruling_from_step(case, reply("Which order?")).decision == "hold"
        ruling = ruling_from_step(case, self.OTHER)
        assert ruling.decision == "replace"
        agent, worker = self.run(env, monkeypatch, [], [ruling])
        assert step(agent).tool_calls == self.OTHER.tool_calls
        assert worker.calls == []

    def test_the_same_call_is_handed_over_again_until_the_handoffs_run_out(self, env, monkeypatch):
        from swarm_uncertainty.handoff import Ruling

        ask = reply("Is it #W1 or #W2?")
        agent, _ = self.run(
            env,
            monkeypatch,
            [ask, ask],
            [Ruling("hold"), Ruling("hold")],
            verdicts=[Review("wrong", self.CONCERN)] * 2,
            max_handoffs=2,
        )
        state = agent.get_init_state()
        for text in ("cancel it", "#W1", "#W1 please"):
            sent, _ = agent.generate_next_message(UserMessage(role="user", content=text), state)
        assert sent.tool_calls == self.CANCEL.tool_calls
        assert agent.handoffs == 2
        assert agent.records[2].extra["review"] == {"verdict": "handoffs_used_up"}


def test_handoff_tally_counts_a_supervisors_rulings():
    from swarm_uncertainty.handoff import tally

    counts = tally([("approve", True), ("hold", True), ("replace", False), ("approve", False)])
    assert counts == {
        "approved a right call": 1,
        "blocked a right call": 1,
        "approved a wrong call": 1,
        "blocked a wrong call": 1,
    }
