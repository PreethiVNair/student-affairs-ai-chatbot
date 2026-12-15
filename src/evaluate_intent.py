from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.inference import predict_intent


# Project paths
ROOT = Path(__file__).resolve().parents[1]

HELDOUT_PATH = ROOT / "data" / "heldout" / "heldout_queries.csv"

MODEL_DIR = ROOT / "model" / "intent"

BASELINE_PATH = MODEL_DIR / "baseline_logistic_regression.joblib"

METADATA_PATH = MODEL_DIR / "metadata.json"

LABELS_PATH = MODEL_DIR / "labels.json"

REPORTS_DIR = ROOT / "reports" / "heldout_intent"


def load_heldout_dataset():
    """Load and validate the final reviewed held-out dataset."""

    if not HELDOUT_PATH.is_file():
        raise FileNotFoundError(
            "Final held-out dataset is not available. "
            "Wait until Member 4 combines and locks the dataset."
        )

    df = pd.read_csv(HELDOUT_PATH)

    required_columns = {
        "query",
        "intent",
        "expected_faq_id",
        "author",
        "reviewer"
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if len(df) != 120:
        raise ValueError(
            f"Expected 120 held-out questions, found {len(df)}."
        )

    # Check required values
    for column in ["query", "intent", "author", "reviewer"]:

        if df[column].isna().any():
            raise ValueError(f"Missing values in {column}.")

        if df[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Empty values in {column}.")

    # Check that questions are reviewed by another member
    if (
        df["author"].str.strip().str.lower()
        == df["reviewer"].str.strip().str.lower()
    ).any():
        raise ValueError("Self-reviewed questions detected.")

    # Validate intent labels
    with open(LABELS_PATH, "r", encoding="utf-8") as file:
        valid_labels = set(json.load(file).keys())

    invalid_labels = set(df["intent"]) - valid_labels

    if invalid_labels:
        raise ValueError(
            f"Invalid intent labels: {invalid_labels}"
        )

    # Check for duplicate questions
    normalized_queries = (
        df["query"]
        .str.lower()
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    if normalized_queries.duplicated().any():
        raise ValueError("Duplicate held-out questions detected.")

    print("Held-out dataset validation successful.")
    print(f"Total questions: {len(df)}")
    print("\nIntent distribution:")
    print(df["intent"].value_counts())

    return df

def validate_no_data_leakage(heldout_df):
    """Check for question overlap with the development dataset."""

    development_path = (
        ROOT / "data" / "processed" / "intent_dataset.csv"
    )

    if not development_path.is_file():
        raise FileNotFoundError(
            "Development dataset is missing."
        )

    development_df = pd.read_csv(development_path)

    def normalize_queries(series):
        return (
            series.astype(str)
            .str.lower()
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

    development_queries = set(
        normalize_queries(development_df["query"])
    )

    heldout_queries = set(
        normalize_queries(heldout_df["query"])
    )

    overlapping_queries = (
        development_queries & heldout_queries
    )

    if overlapping_queries:
        raise ValueError(
            f"Data leakage detected: "
            f"{len(overlapping_queries)} overlapping questions."
        )

    print("Data leakage check passed.")
    print(f"Development questions: {len(development_df)}")
    print(f"Held-out questions: {len(heldout_df)}")
    print("Overlapping questions: 0")
    
    
def generate_predictions(heldout_df):
    """Generate predictions using the saved trained models."""

    if not BASELINE_PATH.is_file():
        raise FileNotFoundError(
            "Saved Logistic Regression model is missing."
        )

    # Load the saved baseline model
    baseline_model = joblib.load(BASELINE_PATH)

    # Load the selected confidence threshold
    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    confidence_threshold = metadata["confidence_threshold"]

    # Create a copy to preserve the original dataset
    results_df = heldout_df.copy()

    # Generate baseline predictions
    results_df["baseline_prediction"] = baseline_model.predict(
        results_df["query"].tolist()
    )

    # Generate DistilBERT + MLP predictions
    mlp_predictions = []
    mlp_confidences = []

    for question in results_df["query"]:

        prediction = predict_intent(question)

        mlp_predictions.append(prediction["intent"])
        mlp_confidences.append(prediction["confidence"])

    results_df["mlp_prediction"] = mlp_predictions
    results_df["mlp_confidence"] = mlp_confidences

    # Compare predictions with actual intent labels
    results_df["baseline_correct"] = (
        results_df["intent"]
        == results_df["baseline_prediction"]
    )

    results_df["mlp_correct"] = (
        results_df["intent"]
        == results_df["mlp_prediction"]
    )

    # Apply the selected confidence threshold
    results_df["above_threshold"] = (
        results_df["mlp_confidence"] >= confidence_threshold
    )

    print("Model predictions generated successfully.")
    print(f"Total questions: {len(results_df)}")
    print(f"Confidence threshold: {confidence_threshold}")

    return results_df

def calculate_evaluation_metrics(results_df):
    """Calculate held-out evaluation metrics for both models."""

    with open(LABELS_PATH, "r", encoding="utf-8") as file:
        labels = list(json.load(file).keys())

    actual_labels = results_df["intent"]

    models = {
        "TF-IDF + Logistic Regression": "baseline_prediction",
        "DistilBERT + MLP": "mlp_prediction"
    }

    metrics = []

    for model_name, prediction_column in models.items():

        predictions = results_df[prediction_column]

        metrics.append({
            "model": model_name,

            "accuracy": accuracy_score(
                actual_labels, predictions
            ),

            "macro_precision": precision_score(
                actual_labels, predictions,
                labels=labels,
                average="macro",
                zero_division=0
            ),

            "macro_recall": recall_score(
                actual_labels, predictions,
                labels=labels,
                average="macro",
                zero_division=0
            ),

            "macro_f1": f1_score(
                actual_labels, predictions,
                labels=labels,
                average="macro",
                zero_division=0
            )
        })

    metrics_df = pd.DataFrame(metrics)

    print("\nFinal Held-out Evaluation Metrics")
    print("-" * 60)
    print(metrics_df.round(4).to_string(index=False))

    return metrics_df


def generate_classification_reports(results_df):
    """Generate confusion matrices and per-class reports."""

    with open(LABELS_PATH, "r", encoding="utf-8") as file:
        labels = list(json.load(file).keys())

    actual_labels = results_df["intent"]

    models = {
        "baseline": "baseline_prediction",
        "mlp": "mlp_prediction"
    }

    reports = {}

    for model_name, prediction_column in models.items():

        predictions = results_df[prediction_column]

        # Generate confusion matrix
        matrix = confusion_matrix(
            actual_labels,
            predictions,
            labels=labels
        )

        matrix_df = pd.DataFrame(
            matrix,
            index=labels,
            columns=labels
        )

        matrix_df.index.name = "actual_intent"
        matrix_df.columns.name = "predicted_intent"

        # Generate classification report
        report = classification_report(
            actual_labels,
            predictions,
            labels=labels,
            output_dict=True,
            zero_division=0
        )

        report_df = pd.DataFrame(report).transpose()

        # Store evaluation results
        reports[model_name] = {
            "confusion_matrix": matrix_df,
            "classification_report": report_df
        }

        print(f"\n{model_name.upper()} Confusion Matrix")
        print(matrix_df.to_string())

        print(f"\n{model_name.upper()} Classification Report")
        print(report_df.round(4).to_string())

    return reports


def evaluate_confidence_threshold(results_df):
    """Evaluate confidence-based intent routing."""

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    threshold = metadata["confidence_threshold"]

    # Identify supported and out-of-scope questions
    supported = results_df["intent"] != "out_of_scope"

    out_of_scope = results_df["intent"] == "out_of_scope"

    predicted_oos = (
        results_df["mlp_prediction"] == "out_of_scope"
    )

    # Identify confident predictions
    confident = results_df["mlp_confidence"] >= threshold

    # Questions allowed to proceed to FAQ retrieval
    proceed = confident & ~predicted_oos

    # Questions referred for further assistance
    rejected = ~proceed

    # Correctly routed supported questions
    correctly_routed = (
        supported & proceed & results_df["mlp_correct"]
    )

    # Store routing decisions
    results_df["routing_decision"] = np.where(
        predicted_oos,
        "out_of_scope",
        np.where(
            ~confident,
            "uncertain_intent",
            "proceed_to_retrieval"
        )
    )

    def safe_divide(numerator, denominator):
        return float(numerator / denominator) if denominator else None

    metrics = {
        "confidence_threshold": float(threshold),

        "total_questions": int(len(results_df)),

        "coverage": float(confident.mean()),

        "accepted_accuracy": safe_divide(
            (confident & results_df["mlp_correct"]).sum(),
            confident.sum()
        ),

        "supported_coverage": safe_divide(
            (supported & proceed).sum(),
            supported.sum()
        ),

        "out_of_scope_rejection": safe_divide(
            (out_of_scope & rejected).sum(),
            out_of_scope.sum()
        ),

        "correct_routing_rate": safe_divide(
            correctly_routed.sum(),
            supported.sum()
        ),

        "low_confidence_count": int((~confident).sum()),

        "proceed_to_retrieval_count": int(proceed.sum()),

        "referred_count": int(rejected.sum())
    }

    print("\nConfidence Threshold Evaluation")
    print("-" * 60)

    for metric, value in metrics.items():
        if isinstance(value, float):
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")

    return metrics


def save_evaluation_reports(
    results_df,
    metrics_df,
    classification_reports,
    confidence_metrics
):
    """Save final held-out evaluation reports."""

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Save all predictions
    results_df.to_csv(
        REPORTS_DIR / "predictions.csv",
        index=False
    )

    # Save model comparison metrics
    metrics_df.to_csv(
        REPORTS_DIR / "model_comparison.csv",
        index=False
    )

    # Save confusion matrices and classification reports
    for model_name, reports in classification_reports.items():

        reports["confusion_matrix"].to_csv(
            REPORTS_DIR / f"{model_name}_confusion_matrix.csv"
        )

        reports["classification_report"].to_csv(
            REPORTS_DIR / f"{model_name}_classification_report.csv"
        )

    # Save incorrectly classified questions
    baseline_errors = results_df[
        ~results_df["baseline_correct"]
    ]

    mlp_errors = results_df[
        ~results_df["mlp_correct"]
    ]

    baseline_errors.to_csv(
        REPORTS_DIR / "baseline_misclassified.csv",
        index=False
    )

    mlp_errors.to_csv(
        REPORTS_DIR / "mlp_misclassified.csv",
        index=False
    )

    # Save confidence threshold results
    with open(
        REPORTS_DIR / "confidence_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(confidence_metrics, file, indent=4)

    # Save final evaluation summary
    summary = {
        "evaluation_type": "heldout_evaluation",
        "dataset_size": int(len(results_df)),
        "model_comparison": metrics_df.to_dict(
            orient="records"
        ),
        "confidence_evaluation": confidence_metrics,
        "baseline_error_count": int(len(baseline_errors)),
        "mlp_error_count": int(len(mlp_errors))
    }

    with open(
        REPORTS_DIR / "heldout_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nFinal evaluation reports saved successfully.")
    print(f"Report directory: {REPORTS_DIR}")
    
    
def main():
    """Run the final held-out intent evaluation."""

    import argparse
    import hashlib

    parser = argparse.ArgumentParser(
        description="Final held-out intent classification evaluation"
    )

    parser.add_argument(
        "--locked",
        action="store_true",
        help="Confirm that the held-out dataset is reviewed and locked."
    )

    args = parser.parse_args()

    # Prevent accidental evaluation
        # Prevent accidental evaluation
    if not args.locked:
        raise RuntimeError(
            "Evaluation blocked: "
            "the held-out dataset must be reviewed and locked."
        )

    # Verify that the held-out dataset is locked
    from src.lock_heldout import LOCK, verify

    if not LOCK.is_file():
        raise RuntimeError(
            "LOCK.json is missing. Lock the held-out dataset first."
        )

    # Verify that locked files have not been modified
    if verify() != 0:
        raise RuntimeError(
            "Held-out dataset has changed after locking."
        )

    # Prevent accidental repeated evaluation
    if (REPORTS_DIR / "heldout_metrics.json").exists():
        raise RuntimeError(
            "Final held-out evaluation results already exist."
        )

    print("=" * 60)
    print("FINAL HELD-OUT INTENT CLASSIFICATION EVALUATION")
    print("=" * 60)

    # Step 1: Load and validate the dataset
    heldout_df = load_heldout_dataset()

    # Step 2: Check for data leakage
    validate_no_data_leakage(heldout_df)

    # Record dataset fingerprint
    dataset_hash = hashlib.sha256(
        HELDOUT_PATH.read_bytes()
    ).hexdigest()

    # Step 3: Generate predictions
    results_df = generate_predictions(heldout_df)

    # Step 4: Calculate performance metrics
    metrics_df = calculate_evaluation_metrics(results_df)

    # Step 5: Generate classification reports
    classification_reports = generate_classification_reports(
        results_df
    )

    # Step 6: Evaluate confidence threshold
    confidence_metrics = evaluate_confidence_threshold(
        results_df
    )

    # Step 7: Save evaluation reports
    save_evaluation_reports(
        results_df,
        metrics_df,
        classification_reports,
        confidence_metrics
    )

    # Record the evaluated dataset version
    (REPORTS_DIR / "dataset_sha256.txt").write_text(
        dataset_hash,
        encoding="utf-8"
    )

    print("\nDataset SHA-256:", dataset_hash)
    print("\nFinal held-out evaluation completed successfully.")


if __name__ == "__main__":
    main()