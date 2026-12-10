
from pathlib import Path

import yaml

from src.safety_checker import check_safety

# Thresholds live in params.yaml (retrieval.faq_min, retrieval.faq_high, intent.conf_min).
# The defaults below are the values selected on development data; they are used only if
# params.yaml cannot be read, so the gate never becomes looser than the documented setting.
_DEFAULTS = {"faq_min": 0.275, "faq_high": 0.45, "conf_min": 0.55}


def _load_thresholds():
    try:
        with open(Path(__file__).resolve().parents[1] / "params.yaml", encoding="utf-8") as file:
            params = yaml.safe_load(file)
        return {
            "faq_min": float(params["retrieval"]["faq_min"]),
            "faq_high": float(params["retrieval"]["faq_high"]),
            "conf_min": float(params["intent"]["conf_min"]),
        }
    except Exception:
        return dict(_DEFAULTS)


THRESHOLDS = _load_thresholds()


def should_escalate(question, distress, intent=None, faq=None):
    """
    Decide whether a student message should be escalated
    to human support.

    Returns:
        {
            "escalate": bool,
            "reason": str
        }
    """

    try:

        # 1. Empty input
        if not isinstance(question, str) or not question.strip():
            return {
                "escalate": True,
                "reason": "empty_input"
            }

        # 2. Safety rules
        safety_result = check_safety(question)

        if safety_result["flagged"]:

            category = safety_result["category"]

            if category == "human_request":
                reason = "human_requested"

            elif category == "empty_input":
                reason = "empty_input"

            else:
                reason = "support_needed"

            return {
                "escalate": True,
                "reason": reason
            }

        # 3. Distress model error
        if not isinstance(distress, dict):
            return {
                "escalate": True,
                "reason": "model_error"
            }

        if "flagged" not in distress or "score" not in distress:
            return {
                "escalate": True,
                "reason": "model_error"
            }

        if not isinstance(distress["flagged"], bool):
            return {
                "escalate": True,
                "reason": "model_error"
            }

        score = distress["score"]

        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not 0.0 <= score <= 1.0
        ):
            return {
                "escalate": True,
                "reason": "model_error"
            }

        # 4. Distress flag
        if distress["flagged"]:
            return {
                "escalate": True,
                "reason": "support_needed"
            }

        # 5. Out-of-scope intent
        if intent is not None:

            if intent.get("intent") == "out_of_scope":
                return {
                    "escalate": True,
                    "reason": "out_of_scope"
                }

            # 6. Low intent confidence
            confidence = intent.get("confidence")

            if (
                not isinstance(confidence, (int, float))
                or isinstance(confidence, bool)
                or not 0.0 <= confidence <= 1.0
            ):
                return {
                    "escalate": True,
                    "reason": "uncertain_intent"
                }

            if confidence < THRESHOLDS["conf_min"]:
                return {
                    "escalate": True,
                    "reason": "uncertain_intent"
                }

        # 7. Intent mismatch
        if intent is not None and faq is not None:

            faq_intent = faq.get("intent")
            predicted_intent = intent.get("intent")
            faq_score = faq.get("score")

            if (
                not isinstance(faq_score, (int, float))
                or isinstance(faq_score, bool)
                or not 0.0 <= faq_score <= 1.0
            ):
                return {
                    "escalate": True,
                    "reason": "no_reliable_match"
                }

            if faq_score < THRESHOLDS["faq_min"]:
                return {
                    "escalate": True,
                    "reason": "no_reliable_match"
                }

            if (
                faq_intent != predicted_intent
                and faq_score < THRESHOLDS["faq_high"]
            ):
                return {
                    "escalate": True,
                    "reason": "intent_mismatch"
                }

        # 8. Conflicting sources
        if faq is not None and faq.get("conflict_group"):
            return {
                "escalate": True,
                "reason": "conflicting_sources"
            }

        # All checks passed
        return {
            "escalate": False,
            "reason": None
        }

    except Exception:
        # Fail safely: unexpected errors must escalate
        return {
            "escalate": True,
            "reason": "model_error"
        }
