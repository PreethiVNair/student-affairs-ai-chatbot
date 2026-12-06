import pandas as pd
import pytest

from src.evaluate_intent import calculate_evaluation_metrics
from src.evaluate_intent import evaluate_confidence_threshold

import json
import src.evaluate_intent as evaluation


def test_evaluation_metrics():

    # Artificial predictions for testing
    results_df = pd.DataFrame({
        "intent": [
            "financial_aid",
            "fees_payments",
            "timetable_courses",
            "out_of_scope"
        ],
        "baseline_prediction": [
            "financial_aid",
            "fees_payments",
            "fees_payments",
            "financial_aid"
        ],
        "mlp_prediction": [
            "financial_aid",
            "fees_payments",
            "timetable_courses",
            "out_of_scope"
        ]
    })

    metrics_df = calculate_evaluation_metrics(results_df)

    # Verify baseline accuracy
    assert metrics_df.iloc[0]["accuracy"] == pytest.approx(0.50)

    # Verify MLP accuracy
    assert metrics_df.iloc[1]["accuracy"] == pytest.approx(1.00)

    # Verify all metrics are within the valid range
    metric_columns = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1"
    ]

    for column in metric_columns:
        assert metrics_df[column].between(0, 1).all()
        
def test_confidence_threshold():

    results_df = pd.DataFrame({
        "intent": [
            "financial_aid",
            "fees_payments",
            "out_of_scope",
            "out_of_scope",
            "timetable_courses"
        ],
        "mlp_prediction": [
            "financial_aid",
            "fees_payments",
            "out_of_scope",
            "financial_aid",
            "fees_payments"
        ],
        "mlp_confidence": [
            0.95,
            0.40,
            0.99,
            0.35,
            0.85
        ],
        "mlp_correct": [
            True,
            True,
            True,
            False,
            False
        ]
    })

    metrics = evaluate_confidence_threshold(results_df)

    # Verify the selected threshold
    assert metrics["confidence_threshold"] == pytest.approx(0.55)

    # Verify confidence metrics
    assert metrics["coverage"] == pytest.approx(3 / 5)
    assert metrics["accepted_accuracy"] == pytest.approx(2 / 3)
    assert metrics["supported_coverage"] == pytest.approx(2 / 3)
    assert metrics["out_of_scope_rejection"] == pytest.approx(1.0)
    assert metrics["correct_routing_rate"] == pytest.approx(1 / 3)

    # Verify routing counts
    assert metrics["low_confidence_count"] == 2
    assert metrics["proceed_to_retrieval_count"] == 2
    assert metrics["referred_count"] == 3

    # Verify individual routing decisions
    assert results_df["routing_decision"].tolist() == [
        "proceed_to_retrieval",
        "uncertain_intent",
        "out_of_scope",
        "uncertain_intent",
        "proceed_to_retrieval"
    ]
    
    
def test_save_evaluation_reports(tmp_path, monkeypatch):

    # Use a temporary directory instead of the real reports folder
    monkeypatch.setattr(evaluation, "REPORTS_DIR", tmp_path)

    # Create artificial predictions
    results_df = pd.DataFrame({
        "intent": [
            "financial_aid",
            "out_of_scope"
        ],
        "baseline_prediction": [
            "financial_aid",
            "fees_payments"
        ],
        "mlp_prediction": [
            "financial_aid",
            "out_of_scope"
        ],
        "mlp_confidence": [0.95, 0.99],
        "baseline_correct": [True, False],
        "mlp_correct": [True, True]
    })

    # Generate evaluation results
    metrics_df = evaluation.calculate_evaluation_metrics(
        results_df
    )

    classification_reports = (
        evaluation.generate_classification_reports(results_df)
    )

    confidence_metrics = (
        evaluation.evaluate_confidence_threshold(results_df)
    )

    # Save reports
    evaluation.save_evaluation_reports(
        results_df,
        metrics_df,
        classification_reports,
        confidence_metrics
    )

    # Verify all expected files
    expected_files = [
        "predictions.csv",
        "model_comparison.csv",
        "baseline_confusion_matrix.csv",
        "baseline_classification_report.csv",
        "mlp_confusion_matrix.csv",
        "mlp_classification_report.csv",
        "baseline_misclassified.csv",
        "mlp_misclassified.csv",
        "confidence_metrics.json",
        "heldout_metrics.json"
    ]

    for filename in expected_files:
        assert (tmp_path / filename).is_file()

    # Verify saved summary
    with open(
        tmp_path / "heldout_metrics.json",
        "r",
        encoding="utf-8"
    ) as file:
        summary = json.load(file)

    assert summary["dataset_size"] == 2
    assert summary["baseline_error_count"] == 1
    assert summary["mlp_error_count"] == 0