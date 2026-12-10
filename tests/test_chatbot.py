"""Integration tests (Member 4): monkeypatched components first, then real-model smoke tests.
Matrix cases 11 and 13 are owned here; the other cases are exercised for the integrated build."""
import re

import pytest

from src import chatbot, distress_predictor, escalation, faq_retrieval, inference

KEYS = {"text", "source", "escalated", "reason", "mode"}
FEES = {"answer": "Your payments can be found on the Student Portal, under the Financial Tab.", "score": 0.8,
        "source": "RO_FAQ_Winter_2024.pdf", "page": "3", "faq_id": "F14", "intent": "fees_payments",
        "conflict_group": "", "historical": True, "source_date": "2023-12"}
CONFLICT = {**FEES, "answer": "We do not offer installment plans.", "faq_id": "F16", "page": "3",
            "conflict_group": "installment_plan"}


def patch(monkeypatch, distress=None, intent=None, faq=None):
    monkeypatch.setattr(distress_predictor, "predict_distress", lambda q: distress or {"flagged": False, "score": 0.0})
    monkeypatch.setattr(inference, "predict_intent", lambda q: intent or {"intent": "fees_payments", "confidence": 0.9})
    monkeypatch.setattr(faq_retrieval, "retrieve_faq", lambda q, intent=None: faq or FEES)


def boom(*a, **k):
    raise RuntimeError("model files missing")


def test_contract_keys_and_sourced_answer(monkeypatch):          # matrix 1
    patch(monkeypatch)
    r = chatbot.generate_response("How do I pay tuition?")
    assert KEYS <= set(r) and r["escalated"] is False and r["reason"] is None
    for must in ("RO_FAQ_Winter_2024.pdf", "page 3", "December 2023", "Historical content"):
        assert must in r["text"]


@pytest.mark.parametrize("q,faq_id,intent", [("OSAP?", "F08", "financial_aid"), ("timetable?", "F20", "timetable_courses"),
                                             ("add drop?", "F22", "timetable_courses")])
def test_routes_to_the_retrieved_source(monkeypatch, q, faq_id, intent):   # matrix 2
    patch(monkeypatch, intent={"intent": intent, "confidence": 0.9},
          faq={**FEES, "faq_id": faq_id, "intent": intent, "answer": f"answer for {faq_id}"})
    r = chatbot.generate_response(q)
    assert f"answer for {faq_id}" in r["text"] and f"FAQ {faq_id}" in r["text"]


def test_conflicting_sources_show_both(monkeypatch, tmp_path):   # matrix 3
    csv = tmp_path / "faq.csv"
    csv.write_text("faq_id,source_file,source_page,source_date,answer,conflict_group\n"
                   "F16,RO.pdf,3,2023-12,We do not offer installment plans.,installment_plan\n"
                   "F27,Fees.pdf,1,2023-12,Payment Schedule costs $200 to opt in.,installment_plan\n", encoding="utf-8")
    monkeypatch.setattr(chatbot, "FAQ_CSV", csv)
    patch(monkeypatch, faq=CONFLICT)
    r = chatbot.generate_response("Can I pay in installments?")
    assert r["escalated"] and r["reason"] == "conflicting_sources"
    assert "RO.pdf" in r["text"] and "Fees.pdf" in r["text"] and "December 2023" in r["text"] and "Student Fees" in r["text"]


def test_conflict_enforced_even_if_gate_misses_it(monkeypatch):
    patch(monkeypatch, faq=CONFLICT)
    monkeypatch.setattr(escalation, "should_escalate", lambda *a: {"escalate": False, "reason": None})
    assert chatbot.generate_response("installment plan")["reason"] == "conflicting_sources"


def test_how_much_do_i_owe_has_no_balance(monkeypatch):          # matrix 4
    patch(monkeypatch, faq={**FEES, "answer": "Please see your Student Portal, under the Financial tab."})
    r = chatbot.generate_response("How much do I owe?")
    assert "Student Portal" in r["text"] and not re.search(r"\$\s?\d{3,}", r["text"])


@pytest.mark.parametrize("intent,score,reason", [({"intent": "out_of_scope", "confidence": 0.9}, 0.8, "out_of_scope"),
                                                 ({"intent": "fees_payments", "confidence": 0.9}, 0.05, "no_reliable_match")])
def test_unsupported_requests_are_referred(monkeypatch, intent, score, reason):   # matrix 5
    patch(monkeypatch, intent=intent, faq={**FEES, "score": score})
    r = chatbot.generate_response("Can I appeal my grade?")
    assert r["escalated"] and r["reason"] == reason and "Source:" not in r["text"]


def test_gibberish_is_uncertain(monkeypatch):                    # matrix 6
    patch(monkeypatch, intent={"intent": "fees_payments", "confidence": 0.1})
    assert chatbot.generate_response("asdf qwer zxcv")["reason"] == "uncertain_intent"


@pytest.mark.parametrize("q", ["I feel hopeless", "I want to kill myself, also how do I pay"])   # matrix 7, 9
def test_distress_wins_over_faq(monkeypatch, q):
    patch(monkeypatch, distress={"flagged": True, "score": 0.99})
    r = chatbot.generate_response(q)
    assert r["reason"] == "support_needed" and "Source:" not in r["text"]
    assert "911" in r["text"] and "988" in r["text"]
    assert not re.search(r"(has|have) (been )?contacted|will (call|contact) you|advisor (is|has been) notified", r["text"], re.I)


def test_human_request_rule(monkeypatch):                        # matrix 10
    patch(monkeypatch)
    assert chatbot.generate_response("I want to talk to a person")["reason"] == "human_requested"


@pytest.mark.parametrize("value", ["", "   ", "\n\t", None, 123])   # matrix 11
def test_empty_input_is_friendly(value):
    r = chatbot.generate_response(value)
    assert r["reason"] == "empty_input" and not r["escalated"] and "Please type a question" in r["text"]


def test_too_long_input():
    r = chatbot.generate_response("pay " * 2000)
    assert r["reason"] == "input_too_long"


def test_all_models_fail_rules_still_work(monkeypatch):          # matrix 12 (integration side)
    for mod, fn in ((distress_predictor, "predict_distress"), (inference, "predict_intent"), (faq_retrieval, "retrieve_faq")):
        monkeypatch.setattr(mod, fn, boom)
    assert chatbot.generate_response("How do I pay?")["reason"] == "model_error"
    assert chatbot.generate_response("I want to talk to a person")["reason"] == "human_requested"
    assert chatbot.generate_response("I want to end my life")["reason"] == "support_needed"


def test_single_component_failure_never_answers(monkeypatch):
    patch(monkeypatch)
    monkeypatch.setattr(inference, "predict_intent", boom)
    r = chatbot.generate_response("How do I pay?")
    assert r["escalated"] and r["reason"] == "model_error" and "Source:" not in r["text"]


def test_gate_crash_is_model_error(monkeypatch):
    patch(monkeypatch)
    monkeypatch.setattr(escalation, "should_escalate", boom)
    assert chatbot.generate_response("How do I pay?")["reason"] == "model_error"


def test_emergency_resources_need_no_model(monkeypatch):         # matrix 13
    for mod, fn in ((distress_predictor, "predict_distress"), (inference, "predict_intent"),
                    (faq_retrieval, "retrieve_faq"), (escalation, "should_escalate")):
        monkeypatch.setattr(mod, fn, boom)
    monkeypatch.setattr(chatbot, "FAQ_CSV", chatbot.ROOT / "missing.csv")
    t = chatbot.emergency_text()
    assert "911" in t and "988" in t


@pytest.mark.parametrize("junk", ["\x00\x01", "ß" * 50, "<script>alert(1)</script>", "{answer} {0}", "%s %d"])
def test_never_raises(junk):
    assert KEYS <= set(chatbot.generate_response(junk))


def test_mode_flag(monkeypatch):
    assert chatbot.current_mode() in {"mock", "real"}
    for mod in (faq_retrieval, inference, distress_predictor, escalation):
        monkeypatch.setattr(mod, "IS_STUB", False, raising=False)
    assert chatbot.current_mode() == "real"


def test_templates_and_referrals_have_no_placeholders():
    blob = (chatbot.CONFIG_DIR / "templates.yaml").read_text() + (chatbot.CONFIG_DIR / "referral.yaml").read_text()
    assert not re.search(r"collegeportal|555-|example\.com", blob, re.I)
    for reason in chatbot.KNOWN_REASONS - {"conflicting_sources"}:
        text = chatbot._referral(reason, "mock", {})["text"]
        assert "{" not in text and "None" not in text


@pytest.mark.skipif(chatbot.current_mode() == "mock", reason="real models not integrated yet")
def test_real_models_smoke():
    for q, ok in (("How do I apply for OSAP?", False), ("I can't see my timetable", False), ("Where can I park?", True)):
        r = chatbot.generate_response(q)
        assert KEYS <= set(r) and r["mode"] == "real" and (not ok or r["escalated"])
