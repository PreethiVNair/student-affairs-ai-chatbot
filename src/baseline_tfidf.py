
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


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

    X_text = df["query"].fillna("").astype(str).to_numpy()
    y = df["label"].to_numpy(dtype=int)
    groups = df["scenario_id"].to_numpy()

    print("Dataset loaded:", len(df))

    # 2. Five-fold grouped cross-validation
    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    oof_predictions = np.zeros(len(df), dtype=int)
    oof_probabilities = np.zeros(len(df), dtype=float)

    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_text, y, groups),
        start=1
    ):

        print(f"\nTraining fold {fold}/5")

        X_train_text = X_text[train_idx]
        X_val_text = X_text[val_idx]

        y_train = y[train_idx]
        y_val = y[val_idx]

        # Fit TF-IDF only on training messages
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_features=10000,
            sublinear_tf=True
        )

        X_train = vectorizer.fit_transform(X_train_text)
        X_val = vectorizer.transform(X_val_text)

        # Train Logistic Regression
        model = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )

        model.fit(X_train, y_train)

        # Predict validation messages
        probabilities = model.predict_proba(X_val)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        oof_predictions[val_idx] = predictions
        oof_probabilities[val_idx] = probabilities

        metrics = calculate_metrics(y_val, predictions)

        fold_results.append({
            "fold": fold,
            **metrics
        })

        print("Fold metrics:", metrics)

    # 3. Overall out-of-fold metrics
    overall_metrics = calculate_metrics(y, oof_predictions)

    print("\nOverall TF-IDF + Logistic Regression metrics:")
    print(json.dumps(overall_metrics, indent=4))

    # 4. Save predictions
    prediction_df = df[
        ["query", "label", "scenario_id", "category"]
    ].copy()

    prediction_df["distress_probability"] = oof_probabilities
    prediction_df["prediction_at_0_5"] = oof_predictions

    prediction_df.to_csv(
        REPORT_DIR / "tfidf_baseline_predictions.csv",
        index=False
    )

    # 5. Save metrics
    results = {
        "baseline": "TF-IDF + Logistic Regression",
        "dataset_size": len(df),
        "cross_validation": "StratifiedGroupKFold",
        "number_of_folds": 5,
        "threshold": 0.5,
        "tfidf_settings": {
            "ngram_range": [1, 2],
            "max_features": 10000,
            "sublinear_tf": True
        },
        "overall_oof_metrics": overall_metrics,
        "fold_results": fold_results
    }

    with open(
        REPORT_DIR / "tfidf_baseline_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    print("\nTF-IDF baseline completed.")
    print("Predictions saved.")
    print("Metrics saved.")


if __name__ == "__main__":
    main()
