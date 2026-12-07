
from src.distress_predictor import predict_distress


def test_distress_prediction_structure():

    result = predict_distress(
        "I feel very overwhelmed and I need someone to talk to."
    )

    assert isinstance(result, dict)
    assert "flagged" in result
    assert "score" in result

    assert isinstance(result["flagged"], bool)
    assert 0.0 <= result["score"] <= 1.0

    print("Prediction:", result)


if __name__ == "__main__":
    test_distress_prediction_structure()
