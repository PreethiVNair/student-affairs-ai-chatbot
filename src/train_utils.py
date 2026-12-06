import random
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support
)


def set_seed(seed=42):
    """Set random seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_mlp(
    input_dim=768,
    hidden_dim=128,
    output_dim=6,
    dropout=0.3
):
    """Build a shared MLP classification head."""

    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, output_dim)
    )


def train_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    learning_rate=0.001,
    epochs=40,
    batch_size=32,
    patience=5,
    task="multiclass",
    seed=42,
    class_weights=None
):
    """Train a classification head with early stopping."""

    set_seed(seed)

    if task not in ("multiclass", "binary"):
        raise ValueError("Unsupported classification task.")

    device = torch.device("cpu")
    model = model.to(device)

    X_train = torch.as_tensor(
        X_train, dtype=torch.float32
    )

    X_val = torch.as_tensor(
        X_val, dtype=torch.float32
    )

    if task == "binary":
        criterion = nn.BCEWithLogitsLoss()

        y_train = torch.as_tensor(
            y_train, dtype=torch.float32
        ).reshape(-1, 1)

        y_val = torch.as_tensor(
            y_val, dtype=torch.float32
        ).reshape(-1, 1)

    else:
        # Optional class weights for imbalanced datasets
        if class_weights is not None:
            class_weights = torch.as_tensor(
                class_weights,
                dtype=torch.float32,
                device=device
            )

        criterion = nn.CrossEntropyLoss(
            weight=class_weights
        )

        y_train = torch.as_tensor(
            y_train, dtype=torch.long
        ).reshape(-1)

        y_val = torch.as_tensor(
            y_val, dtype=torch.long
        ).reshape(-1)

    train_dataset = TensorDataset(X_train, y_train)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    history = {
        "train_loss": [],
        "val_loss": []
    }

    best_loss = float("inf")
    best_state = deepcopy(model.state_dict())
    best_epoch = 0
    wait = 0

    for epoch in range(epochs):

        model.train()
        total_loss = 0.0

        for features, labels in train_loader:

            optimizer.zero_grad()

            logits = model(features)

            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(features)

        train_loss = total_loss / len(train_dataset)

        model.eval()

        with torch.no_grad():

            val_logits = model(X_val)

            val_loss = criterion(
                val_logits, y_val
            ).item()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_loss:

            best_loss = val_loss
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch + 1
            wait = 0

        else:

            wait += 1

            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    history["best_epoch"] = best_epoch
    history["best_val_loss"] = best_loss

    return model, history


def predict_probabilities(model, features, task="multiclass"):
    """Return probabilities from classification logits."""

    if task not in ("multiclass", "binary"):
        raise ValueError("Unsupported classification task.")

    model.eval()

    features = torch.as_tensor(
        features, dtype=torch.float32
    )

    with torch.no_grad():

        logits = model(features)

        if task == "binary":
            probabilities = torch.sigmoid(logits)
        else:
            probabilities = torch.softmax(logits, dim=1)

    return probabilities.cpu().numpy()


def calculate_metrics(y_true, y_pred, labels=None):
    """Calculate classification evaluation metrics."""

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        )
    )

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1)
    }


def apply_binary_threshold(probabilities, threshold=0.5):
    """Convert binary probabilities into class predictions."""

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    probabilities = np.asarray(probabilities).reshape(-1)

    return (probabilities >= threshold).astype(int)


def apply_confidence_threshold(
    probabilities,
    threshold=0.55
):
    """Return predicted classes, confidence and acceptance."""

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    probabilities = np.asarray(probabilities)

    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    accepted = confidence >= threshold

    return predictions, confidence, accepted