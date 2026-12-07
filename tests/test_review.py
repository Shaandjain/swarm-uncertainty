from types import SimpleNamespace as NS

import pytest

from swarm_uncertainty.review import (
    Review,
    call_text,
    feedback_note,
    parse,
    review_request,
    transcript,
)


def msg(role, content=None, calls=()):
    return NS(role=role, content=content, tool_calls=[NS(name=n, arguments=a) for n, a in calls])


def test_transcript_marks_lookups_and_cuts_long_results():
    history = [
        msg("user", "cancel #W1"),
        msg("assistant", calls=[("get_order_details", {"order_id": "#W1"})]),
        msg("tool", "x" * 5000),
    ]
    lines = transcript(history).split("\n")
    assert lines[0] == "USER: cancel #W1"
    assert lines[1] == 'AGENT CALLS: get_order_details({"order_id": "#W1"})'
    assert lines[2] == "TOOL RESULT: " + "x" * 3000


def test_request_holds_policy_conversation_and_call():
    call = call_text(msg("assistant", calls=[("cancel_pending_order", {"order_id": "#W1"})]))
    text = review_request("POLICY", [msg("user", "cancel #W1")], call)
    assert text.startswith("STORE POLICY\nPOLICY\n\nCONVERSATION\nUSER: cancel #W1")
    assert text.endswith('CALL UNDER REVIEW: cancel_pending_order({"order_id": "#W1"})')


def test_parse_reads_a_verdict_and_rejects_unknown_ones():
    assert parse('{"verdict": "wrong", "reason": "r"}', "review")["verdict"] == "wrong"
    assert parse('text {"verdict": "unsure", "reason": "a "b" c"}', "review")["verdict"] == "unsure"
    with pytest.raises(ValueError):
        parse('{"verdict": "match", "reason": ""}', "review")
    with pytest.raises(ValueError):
        parse("no json", "review")


def test_feedback_names_the_call_and_the_reason():
    note = feedback_note("cancel_pending_order", {"order_id": "#W1"}, "Wrong order.")
    assert 'cancel_pending_order({"order_id": "#W1"})' in note and "Wrong order." in note


def test_only_sound_does_not_flag():
    assert not Review("sound").flags and Review("unsure").flags and Review("wrong").flags
