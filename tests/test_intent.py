import math

import pytest

import src.inference as inference

from src.inference import (
    predict_intent,
    load_intent_model,
    validate_encoder_compatibility,
    ModelUnavailableError
)


VALID_INTENTS = {
    "account_portal_privacy",
    "fees_payments",
    "financial_aid",
    "out_of_scope",
    "timetable_courses",
    "withdrawal_refund"
}


def test_prediction_schema():
    """Verify the structure of the prediction result."""

    result = predict_intent(
        "How can I pay my tuition fees?"
    )

    assert isinstance(result, dict)

    assert set(result.keys()) == {
        "intent",
        "confidence"
    }


def test_valid_intent_label():
    """Verify that the predicted intent is supported."""

    result = predict_intent(
        "Where can I find my class schedule?"
    )

    assert result["intent"] in VALID_INTENTS


def test_confidence_range():
    """Verify that confidence is between zero and one."""

    result = predict_intent(
        "How do I apply for financial aid?"
    )

    confidence = result["confidence"]

    assert isinstance(confidence, float)
    assert math.isfinite(confidence)
    assert 0.0 <= confidence <= 1.0


@pytest.mark.parametrize(
    "question",
    ["", "   ", None, 123]
)
def test_invalid_question(question):
    """Verify that invalid inputs are rejected."""

    with pytest.raises(
        ValueError,
        match="Question must be a non-empty string"
    ):
        predict_intent(question)


def test_missing_model_artifacts(monkeypatch, tmp_path):
    """Verify that missing model files raise a clear error."""

    load_intent_model.cache_clear()

    monkeypatch.setattr(
        inference,
        "MODEL_DIR",
        tmp_path
    )

    try:
        with pytest.raises(
            ModelUnavailableError,
            match="Required intent model artifact is missing"
        ):
            load_intent_model()

    finally:
        load_intent_model.cache_clear()


def test_encoder_compatibility():
    """Verify that the saved encoder configuration matches."""

    _, _, metadata = load_intent_model()

    validate_encoder_compatibility(metadata)


def test_encoder_revision_mismatch():
    """Verify that incompatible encoder revisions are rejected."""

    _, _, metadata = load_intent_model()

    invalid_metadata = {
        **metadata,
        "encoder_revision": "incorrect_revision"
    }

    with pytest.raises(
        ModelUnavailableError,
        match="Encoder compatibility mismatch for revision"
    ):
        validate_encoder_compatibility(invalid_metadata)


def test_model_caching():
    """Verify that the model is reused without repeated loading."""

    model1, _, _ = load_intent_model()

    model2, _, _ = load_intent_model()

    assert model1 is model2