"""Provisional intent evaluation using existing trained models."""

import hashlib
import json
import pandas as pd

from src import evaluate_intent as ev
from src.prepare_data import check_leakage
from src.lock_heldout import near_dups

paths = [
    ev.ROOT / "data/heldout/heldout_member2.csv",
    ev.ROOT / "data/heldout/heldout_member4.csv"
]

df = pd.concat(
    [pd.read_csv(p, keep_default_na=False) for p in paths],
    ignore_index=True
)

assert len(df) == 80, "Expected 80 questions"

train = pd.read_csv(
    ev.ROOT / "data/processed/intent_dataset.csv"
)

assert not check_leakage(
    train, [str(p) for p in paths]
), "Training overlap detected"

assert not near_dups(
    df["query"].tolist()
), "Near duplicates detected"

output = ev.ROOT / "reports/provisional_intent"
output.mkdir(parents=True, exist_ok=True)

if (output / "metrics.json").exists():
    raise RuntimeError("Provisional results already exist.")

print("PROVISIONAL INTENT EVALUATION")
print("Peer review incomplete. Dataset not locked.")

results = ev.generate_predictions(df)
metrics = ev.calculate_evaluation_metrics(results)
confidence = ev.evaluate_confidence_threshold(results)

results.to_csv(output / "predictions.csv", index=False)
metrics.to_csv(output / "model_comparison.csv", index=False)

summary = {
    "evaluation_type": "provisional_heldout",
    "dataset_size": len(df),
    "reviewed_rows": int(df["reviewer"].str.strip().ne("").sum()),
    "fully_peer_reviewed": False,
    "dataset_locked": False,
    "dataset_hashes": {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    },
    "model_comparison": metrics.to_dict(orient="records"),
    "confidence_evaluation": confidence
}

(output / "metrics.json").write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8"
)

print("\nProvisional reports saved to:", output)