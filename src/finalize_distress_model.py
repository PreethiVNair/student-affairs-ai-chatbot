
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from torch import nn

from src.embeddings import embed_texts
from src.distress_classifier import build_distress_model
from src.train_utils import train_model


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

SEED = 42
LEARNING_RATE = 0.001
EPOCHS = 40
BATCH_SIZE = 32
PATIENCE = 5
HIDDEN_DIM = 128
DROPOUT = 0.3

DATA_PATH = Path("data/distress/distress_dataset.csv")
THRESHOLD_PATH = Path("reports/distress_threshold.json")
OUTPUT_DIR = Path("model/distress")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)


# --------------------------------------------------
# 2. Load dataset and selected threshold
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
    threshold_info = json.load(file)

threshold = threshold_info["threshold"]

print("Dataset loaded:", len(df))
print("Selected threshold:", threshold)


# --------------------------------------------------
# 3. Generate embeddings
# --------------------------------------------------

print("Generating embeddings...")

X = embed_texts(df["query"].astype(str).tolist())
y = df["label"].astype(int).to_numpy()

print("Embedding shape:", X.shape)


# --------------------------------------------------
# 4. Determine the best number of epochs
# --------------------------------------------------

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y
)

temporary_model = build_distress_model(
    input_dim=X.shape[1],
    hidden_dim=HIDDEN_DIM,
    dropout=DROPOUT
)

temporary_model, history = train_model(
    model=temporary_model,
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    learning_rate=LEARNING_RATE,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    patience=PATIENCE,
    task="binary",
    seed=SEED
)

best_epoch = history["best_epoch"]

print("Selected training epochs:", best_epoch)


# --------------------------------------------------
# 5. Train a fresh model using all 240 messages
# --------------------------------------------------

print("Training final model using all messages...")

torch.manual_seed(SEED)

final_model = build_distress_model(
    input_dim=X.shape[1],
    hidden_dim=HIDDEN_DIM,
    dropout=DROPOUT
)

X_tensor = torch.as_tensor(X, dtype=torch.float32)
y_tensor = torch.as_tensor(
    y, dtype=torch.float32
).reshape(-1, 1)

dataset = TensorDataset(X_tensor, y_tensor)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    final_model.parameters(),
    lr=LEARNING_RATE
)

final_model.train()

for epoch in range(best_epoch):

    total_loss = 0.0

    for features, labels in loader:

        optimizer.zero_grad()

        logits = final_model(features)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(features)

    average_loss = total_loss / len(dataset)

    print(
        f"Epoch {epoch + 1}/{best_epoch} "
        f"- Loss: {average_loss:.4f}"
    )

final_model.eval()


# --------------------------------------------------
# 6. Save final model and metadata
# --------------------------------------------------

model_path = OUTPUT_DIR / "distress_head.pt"
metadata_path = OUTPUT_DIR / "metadata.json"

torch.save(final_model.state_dict(), model_path)

metadata = {
    "input_dim": int(X.shape[1]),
    "hidden_dim": HIDDEN_DIM,
    "dropout": DROPOUT,
    "threshold": threshold,
    "training_samples": len(df),
    "best_epoch": best_epoch,
    "encoder": "distilbert/distilbert-base-uncased",
    "seed": SEED
}

with open(metadata_path, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)

print("\nFinal model saved successfully.")
print("Model:", model_path)
print("Metadata:", metadata_path)
