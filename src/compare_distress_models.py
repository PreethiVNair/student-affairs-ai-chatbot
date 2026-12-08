
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

ROOT_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT_DIR / "reports"

# Load prediction files
rules = pd.read_csv(
    REPORT_DIR / "rules_baseline_predictions.csv"
)

tfidf = pd.read_csv(
    REPORT_DIR / "tfidf_baseline_predictions.csv"
)

distilbert = pd.read_csv(
    REPORT_DIR / "distress_oof_predictions.csv"
)

# Use a common function for all models
def calculate_metrics(actual, predicted):
    return {
        "accuracy": round(accuracy_score(actual, predicted), 4),
        "precision": round(
            precision_score(actual, predicted, zero_division=0), 4
        ),
        "recall": round(
            recall_score(actual, predicted, zero_division=0), 4
        ),
        "f1_score": round(
            f1_score(actual, predicted, zero_division=0), 4
        )
    }

# Calculate consistent positive-class metrics
comparison = {
    "Rules-only": calculate_metrics(
        rules["label"],
        rules["rules_prediction"]
    ),

    "TF-IDF + Logistic Regression": calculate_metrics(
        tfidf["label"],
        tfidf["prediction_at_0_5"]
    ),

    "DistilBERT + Neural Network": calculate_metrics(
        distilbert["label"],
        distilbert["prediction_at_0_5"]
    )
}

# Display comparison
comparison_df = pd.DataFrame(comparison).T
comparison_df.index.name = "Model"

print("\nDISTRESS MODEL COMPARISON")
print("=========================")
print(comparison_df.to_string())

# Save CSV report
comparison_df.to_csv(
    REPORT_DIR / "distress_model_comparison.csv"
)

# Save JSON report
with open(
    REPORT_DIR / "distress_model_comparison.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(comparison, file, indent=4)

print("\nComparison reports saved successfully.")
