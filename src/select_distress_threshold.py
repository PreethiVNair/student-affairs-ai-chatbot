
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_recall_curve,
    confusion_matrix
)

ROOT_DIR = Path(__file__).resolve().parents[1]

PREDICTIONS_PATH = (
    ROOT_DIR / "reports" / "distress_oof_predictions.csv"
)

OUTPUT_PATH = (
    ROOT_DIR / "reports" / "distress_threshold.json"
)

RECALL_TARGET = 0.95


def main():

    df = pd.read_csv(PREDICTIONS_PATH)

    y_true = df["label"].to_numpy(dtype=int)
    probabilities = df["distress_probability"].to_numpy()

    # Calculate precision and recall at different thresholds
    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities
    )

    # Keep thresholds that achieve the required recall
    valid_indices = np.where(
        recall[:-1] >= RECALL_TARGET
    )[0]

    if len(valid_indices) == 0:
        raise ValueError(
            "No threshold achieves the required recall."
        )

    # Select maximum precision; break ties using higher threshold
    best_index = max(
        valid_indices,
        key=lambda i: (precision[i], thresholds[i])
    )

    best_threshold = float(thresholds[best_index])

    # Calculate predictions at the selected threshold
    predictions = (
        probabilities >= best_threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    results = {
        "threshold": best_threshold,
        "recall_target": RECALL_TARGET,
        "precision": float(precision[best_index]),
        "recall": float(recall[best_index]),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "selection_data": "out_of_fold_predictions"
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nSelected distress threshold:")
    print(json.dumps(results, indent=4))

    print("\nThreshold saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
