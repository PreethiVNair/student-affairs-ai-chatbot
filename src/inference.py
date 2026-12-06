from pathlib import Path
from functools import lru_cache
import json

import numpy as np
import torch

from src.embeddings import embed_texts
from src.intent_classifier import build_intent_classifier
from src.train_utils import predict_probabilities

import yaml


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "model" / "intent"


class ModelUnavailableError(RuntimeError):
    """Raised when required model artifacts are unavailable."""
    pass


def validate_encoder_compatibility(metadata):
    """Verify that the encoder matches the trained intent model."""

    encoder_metadata_path = (
        ROOT / "model" / "encoder" / "encoder_metadata.yaml"
    )

    if not encoder_metadata_path.is_file():
        raise ModelUnavailableError(
            "Encoder metadata file is missing."
        )

    with open(
        encoder_metadata_path, "r", encoding="utf-8"
    ) as file:
        encoder_metadata = yaml.safe_load(file)

    expected_values = {
        "model_id": metadata["encoder_model_id"],
        "revision": metadata["encoder_revision"],
        "embedding_dim": metadata["input_dim"],
        "pooling": metadata["pooling"]
    }

    for key, expected in expected_values.items():

        actual = encoder_metadata.get(key)

        if actual != expected:
            raise ModelUnavailableError(
                f"Encoder compatibility mismatch for {key}. "
                f"Expected: {expected}, Found: {actual}"
            )


@lru_cache(maxsize=1)
def load_intent_model():
    """Load the trained intent model and metadata once."""

    weights_path = MODEL_DIR / "intent_model.pt"
    labels_path = MODEL_DIR / "labels.json"
    metadata_path = MODEL_DIR / "metadata.json"

    # Verify that all required artifacts exist
    for path in [weights_path, labels_path, metadata_path]:
        if not path.is_file():
            raise ModelUnavailableError(
                f"Required intent model artifact is missing: {path}"
            )

    try:
        # Load model configuration
        with open(metadata_path, "r", encoding="utf-8") as file:
            metadata = json.load(file)
            
        # Verify encoder compatibility
        validate_encoder_compatibility(metadata)

        # Load label mapping
        with open(labels_path, "r", encoding="utf-8") as file:
            label_to_id = json.load(file)

        id_to_label = {
            index: label
            for label, index in label_to_id.items()
        }

        if set(id_to_label) != set(range(metadata["num_classes"])):
            raise ValueError("Invalid intent label mapping.")

        # Reconstruct the MLP architecture
        model = build_intent_classifier(
            input_dim=metadata["input_dim"],
            hidden_dim=metadata["hidden_dim"],
            num_classes=metadata["num_classes"],
            dropout=metadata["dropout"]
        )

        # Load the trained weights
        state_dict = torch.load(
            weights_path,
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(state_dict)

        model.eval()

    except Exception as error:
        raise ModelUnavailableError(
            f"Unable to load intent model: {error}"
        ) from error

    return model, id_to_label, metadata


def predict_intent(question):
    """Predict the intent and confidence of a student question."""

    # Validate the input
    if not isinstance(question, str) or not question.strip():
        raise ValueError(
            "Question must be a non-empty string."
        )

    question = question.strip()

    # Load the saved model
    model, id_to_label, metadata = load_intent_model()

    try:
        # Generate the DistilBERT embedding
        embeddings = embed_texts(
            [question],
            batch_size=metadata["batch_size"],
            max_length=metadata["max_length"]
        )

        # Generate class probabilities
        probabilities = predict_probabilities(
            model,
            embeddings,
            task="multiclass"
        )[0]

        if not np.isfinite(probabilities).all():
            raise ValueError("Invalid prediction probabilities.")

        predicted_id = int(np.argmax(probabilities))

        confidence = float(probabilities[predicted_id])

    except Exception as error:
        raise ModelUnavailableError(
            f"Intent prediction failed: {error}"
        ) from error

    return {
        "intent": id_to_label[predicted_id],
        "confidence": confidence
    }