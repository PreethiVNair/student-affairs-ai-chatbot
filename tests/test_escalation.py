
import pytest

import src.escalation as escalation


# Use a safe default so these tests focus on escalation decisions.
@pytest.fixture(autouse=True)
def mock_safety_rules(monkeypatch):
    monkeypatch.setattr(
        escalation,
        "check_safety",
        lambda question: {
            "flagged": False,
            "category": "none",
            "matched_phrase": None
        }
    )


def normal_distress():
    return {"flagged": False, "score": 0.10}


def test_empty_input():
    result = escalation.should_escalate("", normal_distress())
    assert result == {
        "escalate": True,
        "reason": "empty_input"
    }


def test_human_request(monkeypatch):
    monkeypatch.setattr(
        escalation,
        "check_safety",
        lambda question: {
            "flagged": True,
            "category": "human_request",
            "matched_phrase": "talk to a person"
        }
    )

    result = escalation.should_escalate(
        "I want to talk to a person",
        normal_distress()
    )

    assert result["escalate"] is True
    assert result["reason"] == "human_requested"


def test_high_risk_rule(monkeypatch):
    monkeypatch.setattr(
        escalation,
        "check_safety",
        lambda question: {
            "flagged": True,
            "category": "high_risk",
            "matched_phrase": "high-risk phrase"
        }
    )

    result = escalation.should_escalate(
        "Example message",
        normal_distress()
    )

    assert result["escalate"] is True
    assert result["reason"] == "support_needed"


def test_distress_flag():
    result = escalation.should_escalate(
        "I need help",
        {"flagged": True, "score": 0.95}
    )

    assert result["escalate"] is True
    assert result["reason"] == "support_needed"


def test_model_error():
    result = escalation.should_escalate(
        "Where can I find my timetable?",
        None
    )

    assert result["escalate"] is True
    assert result["reason"] == "model_error"


def test_out_of_scope():
    result = escalation.should_escalate(
        "Example question",
        normal_distress(),
        intent={"intent": "out_of_scope", "confidence": 0.90}
    )

    assert result["escalate"] is True
    assert result["reason"] == "out_of_scope"


def test_low_intent_confidence():
    result = escalation.should_escalate(
        "Example question",
        normal_distress(),
        intent={"intent": "fees", "confidence": 0.40}
    )

    assert result["escalate"] is True
    assert result["reason"] == "uncertain_intent"


def test_no_reliable_faq_match():
    result = escalation.should_escalate(
        "Example question",
        normal_distress(),
        intent={"intent": "fees", "confidence": 0.90},
        faq={"intent": "fees", "score": 0.20}
    )

    assert result["escalate"] is True
    assert result["reason"] == "no_reliable_match"


def test_intent_mismatch():
    result = escalation.should_escalate(
        "Example question",
        normal_distress(),
        intent={"intent": "fees", "confidence": 0.90},
        faq={"intent": "registration", "score": 0.35}
    )

    assert result["escalate"] is True
    assert result["reason"] == "intent_mismatch"


def test_conflicting_sources():
    result = escalation.should_escalate(
        "Example question",
        normal_distress(),
        intent={"intent": "fees", "confidence": 0.90},
        faq={
            "intent": "fees",
            "score": 0.80,
            "conflict_group": "fees_2024"
        }
    )

    assert result["escalate"] is True
    assert result["reason"] == "conflicting_sources"


def test_no_escalation_needed():
    result = escalation.should_escalate(
        "Where can I find my timetable?",
        normal_distress(),
        intent={"intent": "registration", "confidence": 0.90},
        faq={
            "intent": "registration",
            "score": 0.80,
            "conflict_group": None
        }
    )

    assert result["escalate"] is False
    assert result["reason"] is None


def test_unexpected_error_escalates(monkeypatch):
    def raise_error(question):
        raise RuntimeError("Simulated safety checker failure")

    monkeypatch.setattr(
        escalation,
        "check_safety",
        raise_error
    )

    result = escalation.should_escalate(
        "Example question",
        normal_distress()
    )

    assert result["escalate"] is True
    assert result["reason"] == "model_error"
