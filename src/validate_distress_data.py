
import pandas as pd
from pathlib import Path

# Locate the dataset
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "distress" / "distress_dataset.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Check required columns
required_columns = [
    "query", "label", "scenario_id",
    "category", "origin", "author"
]

print("Dataset shape:", df.shape)

print("\nColumn check:")
print(df.columns.tolist())

print("\nMessages per category:")
print(df["category"].value_counts())

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate messages:", df["query"].duplicated().sum())
print("Duplicate scenario IDs:", df["scenario_id"].duplicated().sum())

# Basic validation
assert list(df.columns) == required_columns
assert len(df) == 240
assert df["label"].isin([0, 1]).all()
assert df["query"].notna().all()
assert df["scenario_id"].is_unique

print("\nDataset validation completed successfully!")
