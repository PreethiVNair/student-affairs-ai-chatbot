"""generate_response(): the section 5 decision flow with deterministic templates.  (Member 4)

Flow: validate input -> distress -> intent -> FAQ retrieval over the whole KB -> should_escalate() gate
      -> sourced template answer (7a) or referral (7b).  Never raises; any failure becomes a safe referral.

Components are called through src.<module> at call time (so tests can monkeypatch them) and every call is
wrapped: a failure counts as an escalation (reason model_error), but rule hits from should_escalate
(human_requested / support_needed) keep priority.  No generative text, no logging of student messages.

Returned dict: {text, source, escalated, reason, mode, details}.  mode is 'mock' while any component is a
stub (module attribute IS_STUB = True) and 'real' otherwise.  details holds non-sensitive diagnostics for the UI.
"""
from __future__ import annotations

import csv
import importlib
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"
FAQ_CSV = ROOT / "data" / "curated" / "faq_reviewed.csv"
COMPONENTS = ("faq_retrieval", "inference", "distress_predictor", "escalation")
KEPT_REASONS = {"support_needed", "human_requested"}      # safety reasons are never overridden
KNOWN_REASONS = {"support_needed", "human_requested", "uncertain_intent", "no_reliable_match",
                 "intent_mismatch", "out_of_scope", "conflicting_sources", "model_error", "empty_input"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]
HARDCODED_FALLBACK = ("Something went wrong, so I can't answer safely right now. Please contact a Student Success "
                      "Advisor through the official Conestoga College website (conestogac.on.ca). If you need urgent "
                      "help, call 911 (emergencies) or 988 (Suicide Crisis Helpline, Canada).")


# ---------------------------------------------------------------- configuration
@lru_cache(maxsize=None)
def _yaml(name):
    try:
        with open(CONFIG_DIR / name, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def templates():
    return _yaml("templates.yaml")


def referral():
    return _yaml("referral.yaml")


def banner():
    return templates().get("banner", "Educational PoC - FAQ content is from Winter 2024")


def _clean(text):
    return " ".join(str(text).split())


def _resources():
    """configs/referral.yaml (Member 3): {'resources': [{id, name, contact, source_url, verified_on, ...}]}"""
    return {r["id"]: r for r in (referral().get("resources") or []) if isinstance(r, dict) and r.get("id")}


def _resource_line(rid, fallback):
    r = _resources().get(rid)
    if not r or not r.get("contact"):
        return fallback
    extra = f" ({r['portal_url']})" if r.get("portal_url") else ""
    return f"{r.get('name', fallback)}: {_clean(r['contact'])}{extra}"


_GENERIC_SITE = "https://www.conestogac.on.ca/"


def ssa_contact():
    line = _resource_line("ssa", "")
    if line:
        return "Please contact a " + line + "."
    return ("Please contact a Student Success Advisor through the official Conestoga College website "
            f"({_GENERIC_SITE}).")


def fees_contact():
    return f"Student Fees (see the official Conestoga College website, {_GENERIC_SITE})"


def emergency_text():
    """Static resources for the always-visible emergency button.  Needs no model, no data file."""
    lines = [_resource_line(rid, "") for rid in ("emergency_services", "suicide_crisis_helpline", "campus_security")]
    lines = [l for l in lines if l]
    if not lines:      # config unreadable: hard-coded last resort (well-known Canadian numbers)
        lines = ["Emergency (police, fire, ambulance): 911", "9-8-8 Suicide Crisis Helpline (Canada, call or text): 988"]
    return " | ".join(lines)


# ---------------------------------------------------------------- helpers
def _call(module, func, *args):
    """Call src.<module>.<func> at call time.  Returns (result, error_name)."""
    try:
        mod = importlib.import_module(f"src.{module}")
        return getattr(mod, func)(*args), None
    except Exception as exc:      # a failing component must never crash the app
        return None, type(exc).__name__


def current_mode():
    """'mock' while any component is a stub, else 'real'."""
    for name in COMPONENTS:
        try:
            if getattr(importlib.import_module(f"src.{name}"), "IS_STUB", False):
                return "mock"
        except Exception:
            continue
    return "real"


def warmup():
    """Load the models once (called from a cached Streamlit resource).  Failures are ignored here;
    generate_response() reports them as model_error."""
    for module, func in (("inference", "predict_intent"), ("distress_predictor", "predict_distress")):
        _call(module, func, "hello")
    return current_mode()


def _fmt_date(value):
    value = str(value or "").strip()
    try:
        year, month = value.split("-")[:2]
        return f"{MONTHS[int(month) - 1]} {year}"
    except Exception:
        return value or templates().get("default_source_date", "December 2023")


def _result(text, source, escalated, reason, mode, details=None):
    return {"text": text, "source": source, "escalated": escalated, "reason": reason, "mode": mode,
            "details": details or {}}


def _render(name, **fields):
    return templates()["referrals"][name].format(**fields).strip()


def _referral(reason, mode, details, statements="", source=None):
    if reason not in KNOWN_REASONS:
        reason = "model_error"
    tmpl = templates()
    text = _render(reason, ssa_contact=ssa_contact(), emergency=emergency_text(), fees_contact=fees_contact(),
                   statements=statements, max_chars=tmpl.get("max_chars", 1000),
                   historical_notice=tmpl.get("historical_notice", "").format(
                       source_date=tmpl.get("default_source_date", "December 2023")))
    return _result(text, source, True, reason, mode, details)


def _conflict_rows(faq):
    """Every source statement of the retrieved row's conflict_group, read from the curated CSV."""
    group = faq.get("conflict_group")
    rows = []
    try:
        with open(FAQ_CSV, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("conflict_group") == group]
    except Exception:
        pass
    if not rows:      # CSV unavailable: at least show the statement we hold
        rows = [{"source_file": faq.get("source"), "source_page": faq.get("page"),
                 "source_date": faq.get("source_date"), "answer": faq.get("answer")}]
    return rows


def _statements(rows):
    tmpl = templates()
    return "\n\n".join(tmpl["conflict_statement"].format(
        source=r.get("source_file"), page=r.get("source_page"), source_date=_fmt_date(r.get("source_date")),
        answer=_clean(r.get("answer", ""))).strip() for r in rows)


# ---------------------------------------------------------------- main entry
def generate_response(question):
    mode = current_mode()
    try:
        return _generate(question, mode)
    except Exception:
        return _result(templates().get("safe_fallback", HARDCODED_FALLBACK), None, True, "model_error", mode)


def _generate(question, mode):
    tmpl = templates()
    if not isinstance(question, str) or not question.strip():
        return _result(_render("empty_input"), None, False, "empty_input", mode)
    q = question.strip()
    if len(q) > tmpl.get("max_chars", 1000):
        return _result(_render("input_too_long", max_chars=tmpl.get("max_chars", 1000)), None, False,
                       "input_too_long", mode)

    # 2-4. distress, intent, retrieval over the whole knowledge base (no intent filter)
    distress, d_err = _call("distress_predictor", "predict_distress", q)
    if d_err or not isinstance(distress, dict):
        distress, d_err = {"flagged": None, "score": None, "error": d_err or "bad_output"}, d_err or "bad_output"
    intent, i_err = _call("inference", "predict_intent", q)
    if i_err or not isinstance(intent, dict):
        intent, i_err = {"intent": None, "confidence": None, "error": i_err or "bad_output"}, i_err or "bad_output"
    faq, f_err = _call("faq_retrieval", "retrieve_faq", q)
    if f_err or not isinstance(faq, dict):
        faq, f_err = None, f_err or "bad_output"
    any_error = bool(d_err or i_err or f_err)

    # 5-6. gate (Member 3 owns the order; rule hits always win)
    decision, g_err = _call("escalation", "should_escalate", q, distress, intent, faq)
    if g_err or not isinstance(decision, dict) or "escalate" not in decision:
        decision = {"escalate": True, "reason": "model_error"}
    escalate, reason = bool(decision["escalate"]), decision.get("reason")
    if any_error and reason not in KEPT_REASONS:
        escalate, reason = True, "model_error"           # a failed component can never produce an answer
    if not escalate and isinstance(faq, dict) and faq.get("conflict_group"):
        escalate, reason = True, "conflicting_sources"   # guide section 5 step 5, enforced even if the gate misses it

    details = {"faq_id": (faq or {}).get("faq_id"), "retrieval_score": (faq or {}).get("score"),
               "intent": intent.get("intent"), "intent_confidence": intent.get("confidence"),
               "distress_score": distress.get("score"), "component_errors": [e for e in (d_err, i_err, f_err, g_err) if e]}

    if escalate:
        if reason == "conflicting_sources" and isinstance(faq, dict):
            rows = _conflict_rows(faq)
            source = "; ".join(f"{r.get('source_file')}, p. {r.get('source_page')}" for r in rows)
            return _referral(reason, mode, details, statements=_statements(rows), source=source)
        return _referral(reason, mode, details)

    # 7a. sourced template answer
    if not isinstance(faq, dict) or not faq.get("answer"):
        return _referral("model_error", mode, details)
    source_date = _fmt_date(faq.get("source_date"))
    notice = tmpl["historical_notice"].format(source_date=source_date)
    text = tmpl["answer"].format(answer=_clean(faq["answer"]), source=faq.get("source"), page=faq.get("page"),
                                 faq_id=faq.get("faq_id"), source_date=source_date, historical_notice=_clean(notice))
    return _result(text.strip(), f"{faq.get('source')}, p. {faq.get('page')}", False, None, mode, details)
