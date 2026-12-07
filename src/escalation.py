
from src.safety_checker import check_safety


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

            if confidence < 0.55:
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

            if faq_score < 0.275:
                return {
                    "escalate": True,
                    "reason": "no_reliable_match"
                }

            if (
                faq_intent != predicted_intent
                and faq_score < 0.45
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
