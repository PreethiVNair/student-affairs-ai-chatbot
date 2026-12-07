
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.embeddings import embed_texts
from src.distress_classifier import build_distress_model
from src.train_utils import (
    train_model,
    predict_probabilities,
    apply_binary_threshold,
    calculate_metrics,
    set_seed
)


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "distress" / "distress_dataset.csv"
REPORT_DIR = ROOT_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    set_seed(42)

    # 1. Load dataset
    df = pd.read_csv(DATA_PATH)

    X_text = df["query"].tolist()
    y = df["label"].to_numpy(dtype=int)
    groups = df["scenario_id"].to_numpy()

    print("Dataset loaded:", len(df))
    print("Generating embeddings...")

    # 2. Generate shared DistilBERT embeddings
    X = embed_texts(
        X_text,
        batch_size=32,
        max_length=128
    )

    print("Embedding shape:", X.shape)

    # 3. Five-fold grouped cross-validation
    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    oof_probabilities = np.zeros(len(df))
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y, groups),
        start=1
    ):

        print(f"\nTraining fold {fold}/5")

        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Build a fresh binary classification head
        model = build_distress_model(
            input_dim=768,
            hidden_dim=128,
            dropout=0.3
        )

        # Train using Member 2's shared utility
        model, history = train_model(
            model,
            X_train,
            y_train,
            X_val,
            y_val,
            learning_rate=0.001,
            epochs=40,
            batch_size=32,
            patience=5,
            task="binary",
            seed=42
        )

        # Predict probabilities for this validation fold
        probabilities = predict_probabilities(
            model,
            X_val,
            task="binary"
        ).reshape(-1)

        oof_probabilities[val_idx] = probabilities

        predictions = apply_binary_threshold(
            probabilities,
            threshold=0.5
        )

        metrics = calculate_metrics(
            y_val,
            predictions,
            labels=[0, 1]
        )

        fold_results.append({
            "fold": fold,
            "best_epoch": history["best_epoch"],
            "best_val_loss": history["best_val_loss"],
            **metrics
        })

        print("Fold metrics:", metrics)

    # 4. Calculate overall out-of-fold metrics
    oof_predictions = apply_binary_threshold(
        oof_probabilities,
        threshold=0.5
    )

    overall_metrics = calculate_metrics(
        y,
        oof_predictions,
        labels=[0, 1]
    )

    print("\nOverall out-of-fold metrics:")
    print(overall_metrics)

    # 5. Save out-of-fold predictions
    oof_df = df[
        ["query", "label", "scenario_id", "category"]
    ].copy()

    oof_df["distress_probability"] = oof_probabilities
    oof_df["prediction_at_0_5"] = oof_predictions

    oof_df.to_csv(
        REPORT_DIR / "distress_oof_predictions.csv",
        index=False
    )

    # 6. Save cross-validation metrics
    results = {
        "dataset_size": len(df),
        "embedding_dimension": int(X.shape[1]),
        "cross_validation": "StratifiedGroupKFold",
        "number_of_folds": 5,
        "group_column": "scenario_id",
        "initial_threshold": 0.5,
        "fold_results": fold_results,
        "overall_oof_metrics": overall_metrics
    }

    with open(
        REPORT_DIR / "distress_cv_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    print("\nCross-validation completed.")
    print("OOF predictions saved.")
    print("CV metrics saved.")


if __name__ == "__main__":
    main()
