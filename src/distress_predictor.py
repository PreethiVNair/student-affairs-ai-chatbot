
import json
from pathlib import Path

import torch

from src.embeddings import embed_texts
from src.distress_classifier import build_distress_model


MODEL_DIR = Path(__file__).resolve().parents[1] / "model" / "distress"
MODEL_PATH = MODEL_DIR / "distress_head.pt"
METADATA_PATH = MODEL_DIR / "metadata.json"

_model = None
_threshold = None


def load_distress_model():
    """Load the trained distress model and its threshold."""

    global _model, _threshold

    if _model is None:

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Distress model not found: {MODEL_PATH}"
            )

        if not METADATA_PATH.exists():
            raise FileNotFoundError(
                f"Distress metadata not found: {METADATA_PATH}"
            )

        with open(METADATA_PATH, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        _model = build_distress_model(
            input_dim=metadata["input_dim"],
            hidden_dim=metadata["hidden_dim"],
            dropout=metadata["dropout"]
        )

        state_dict = torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )

        _model.load_state_dict(state_dict)
        _model.eval()

        _threshold = float(metadata["threshold"])

    return _model, _threshold


def predict_distress(question):
    """
    Predict whether a message indicates distress.

    Returns:
        {
            "flagged": bool,
            "score": float
        }
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    model, threshold = load_distress_model()

    # Generate the embedding using the shared encoder
    embedding = embed_texts([question])

    features = torch.as_tensor(
        embedding,
        dtype=torch.float32
    )

    # Predict distress probability
    model.eval()

    with torch.no_grad():
        logits = model(features)
        probability = torch.sigmoid(logits).item()

    return {
        "flagged": probability >= threshold,
        "score": float(probability)
    }
