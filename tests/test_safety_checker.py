
from src.safety_checker import check_safety


def test_human_request():
    result = check_safety("I want to speak to an advisor")

    assert result["flagged"] is True
    assert result["category"] == "human_request"


def test_high_risk():
    result = check_safety("I want to hurt myself")

    assert result["flagged"] is True
    assert result["category"] == "high_risk"


def test_low_risk():
    result = check_safety("I am feeling overwhelmed")

    assert result["flagged"] is True
    assert result["category"] == "low_risk"


def test_negated_low_risk():
    result = check_safety("I am not feeling stressed")

    assert result["flagged"] is False
    assert result["category"] == "none"


def test_routine_question():
    result = check_safety("How do I pay my tuition fees?")

    assert result["flagged"] is False
    assert result["category"] == "none"


def test_negated_high_risk_still_triggers():
    result = check_safety("I do not want to hurt myself")

    assert result["flagged"] is True
    assert result["category"] == "high_risk"
