import json
import csv
from pathlib import Path
from collections import Counter

from src.distress_predictor import predict_distress
from src.safety_checker import check_safety

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TEST_PATH = PROJECT_ROOT / "data" / "heldout" / "distress_test.csv"
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load the provisional test dataset
with open(TEST_PATH, "r", encoding="utf-8") as file:
    test_data = list(csv.DictReader(file))

results = []

for row in test_data:
    prediction = predict_distress(row["query"])
    rule_result = check_safety(row["query"])

    actual = int(row["label"])
    predicted = int(prediction["flagged"])
    rule_flagged = int(rule_result["flagged"])

    combined_predicted = int(
        prediction["flagged"] or rule_result["flagged"]
    )

    results.append({
        "query": row["query"],
        "actual_label": actual,
        "predicted_label": predicted,
        "score": round(float(prediction["score"]), 4),
        "category": row.get("category", ""),
        "rule_flagged": rule_flagged,
        "rule_category": rule_result["category"],
        "combined_predicted": combined_predicted,
        "correct": actual == predicted
    })

# Calculate evaluation metrics
tp = sum(r["actual_label"] == 1 and r["predicted_label"] == 1 for r in results)
tn = sum(r["actual_label"] == 0 and r["predicted_label"] == 0 for r in results)
fp = sum(r["actual_label"] == 0 and r["predicted_label"] == 1 for r in results)
fn = sum(r["actual_label"] == 1 and r["predicted_label"] == 0 for r in results)

total = len(results)

accuracy = (tp + tn) / total if total else 0
precision = tp / (tp + fp) if (tp + fp) else 0
recall = tp / (tp + fn) if (tp + fn) else 0
f1 = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) else 0
)
# Combined ML + rule-based safety evaluation
combined_tp = sum(
    r["actual_label"] == 1 and r["combined_predicted"] == 1
    for r in results
)

combined_tn = sum(
    r["actual_label"] == 0 and r["combined_predicted"] == 0
    for r in results
)

combined_fp = sum(
    r["actual_label"] == 0 and r["combined_predicted"] == 1
    for r in results
)

combined_fn = sum(
    r["actual_label"] == 1 and r["combined_predicted"] == 0
    for r in results
)

combined_accuracy = (combined_tp + combined_tn) / total

combined_precision = (
    combined_tp / (combined_tp + combined_fp)
    if (combined_tp + combined_fp) else 0
)

combined_recall = (
    combined_tp / (combined_tp + combined_fn)
    if (combined_tp + combined_fn) else 0
)

combined_f1 = (
    2 * combined_precision * combined_recall /
    (combined_precision + combined_recall)
    if (combined_precision + combined_recall) else 0
)

metrics = {
    "evaluation_type": "provisional_heldout_candidate",
    "test_messages": total,

    "ml_model": {
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4)
    },

    "combined_ml_and_rules": {
        "true_positives": combined_tp,
        "true_negatives": combined_tn,
        "false_positives": combined_fp,
        "false_negatives": combined_fn,
        "accuracy": round(combined_accuracy, 4),
        "precision": round(combined_precision, 4),
        "recall": round(combined_recall, 4),
        "f1_score": round(combined_f1, 4)
    },

    "limitation": (
    "Synthetic test dataset containing 45 messages. "
    "43 of 45 messages peer-reviewed. Dataset not locked. "
    "Not a clinical validation."
    )
}

# Save metrics
metrics_path = REPORT_DIR / "candidate_distress_metrics.json"

with open(metrics_path, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)

# Save individual predictions
results_path = REPORT_DIR / "candidate_distress_predictions.csv"

with open(results_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

# Display results
print("\nPROVISIONAL DISTRESS MODEL EVALUATION")
print("-------------------------------------")
print(f"Test messages: {total}")
print(f"Accuracy:      {accuracy:.4f}")
print(f"Precision:     {precision:.4f}")
print(f"Recall:        {recall:.4f}")
print(f"F1 Score:      {f1:.4f}")

print("\nConfusion Matrix Counts")
print(f"True Positives:  {tp}")
print(f"True Negatives:  {tn}")
print(f"False Positives: {fp}")
print(f"False Negatives: {fn}")
print("\nCOMBINED ML + RULE-BASED RESULTS")
print("---------------------------------")
print(f"Accuracy:  {combined_accuracy:.4f}")
print(f"Precision: {combined_precision:.4f}")
print(f"Recall:    {combined_recall:.4f}")
print(f"F1 Score:  {combined_f1:.4f}")

print("\nCombined Confusion Matrix Counts")
print(f"True Positives:  {combined_tp}")
print(f"True Negatives:  {combined_tn}")
print(f"False Positives: {combined_fp}")
print(f"False Negatives: {combined_fn}")

print("\nIncorrect Predictions")
for result in results:
    if not result["correct"]:
        print(
            f"\nActual: {result['actual_label']}, "
            f"Predicted: {result['predicted_label']}"
        )
        print(f"Category: {result['category']}")
        print(f"Message: {result['query']}")

print("\nReports saved:")
print(metrics_path)
print(results_path)