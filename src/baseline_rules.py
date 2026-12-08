
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.safety_checker import check_safety


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "distress" / "distress_dataset.csv"
REPORT_DIR = ROOT_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def calculate_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(
            precision_score(y_true, y_pred, zero_division=0), 4
        ),
        "recall": round(
            recall_score(y_true, y_pred, zero_division=0), 4
        ),
        "f1_score": round(
            f1_score(y_true, y_pred, zero_division=0), 4
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }


def main():

    # 1. Load dataset
    df = pd.read_csv(DATA_PATH)

    X_text = df["query"].tolist()
    y = df["label"].to_numpy(dtype=int)
    groups = df["scenario_id"].to_numpy()

    print("Dataset loaded:", len(df))

    # 2. Apply existing safety rules
    predictions = []

    for message in X_text:
        result = check_safety(message)
        predictions.append(int(result["flagged"]))

    # 3. Overall rules-only metrics
    overall_metrics = calculate_metrics(y, predictions)

    print("\nRules-only overall metrics:")
    print(json.dumps(overall_metrics, indent=4))

    # 4. Five-fold evaluation using the same splits
    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_text, y, groups),
        start=1
    ):

        y_val = y[val_idx]
        predictions_val = [
            predictions[i] for i in val_idx
        ]

        metrics = calculate_metrics(
            y_val,
            predictions_val
        )

        fold_results.append({
            "fold": fold,
            **metrics
        })

        print(f"\nFold {fold} metrics:")
        print(metrics)

    # 5. Save individual predictions
    prediction_df = df[
        ["query", "label", "scenario_id", "category"]
    ].copy()

    prediction_df["rules_prediction"] = predictions

    prediction_df.to_csv(
        REPORT_DIR / "rules_baseline_predictions.csv",
        index=False
    )

    # 6. Save metrics
    results = {
        "baseline": "rules_only",
        "dataset_size": len(df),
        "cross_validation": "StratifiedGroupKFold",
        "number_of_folds": 5,
        "overall_metrics": overall_metrics,
        "fold_results": fold_results
    }

    with open(
        REPORT_DIR / "rules_baseline_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    print("\nRules-only baseline completed.")
    print("Predictions saved.")
    print("Metrics saved.")


if __name__ == "__main__":
    main()
