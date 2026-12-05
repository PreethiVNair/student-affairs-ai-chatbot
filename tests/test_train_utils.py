import numpy as np

from src.train_utils import (
    set_seed,
    build_mlp,
    train_model,
    predict_probabilities,
    apply_binary_threshold,
    apply_confidence_threshold
)


def test_multiclass_training():
    set_seed(42)

    X = np.random.randn(60, 768).astype(np.float32)
    y = np.tile(np.arange(6), 10)

    model = build_mlp(output_dim=6)

    model, history = train_model(
        model,
        X[:48],
        y[:48],
        X[48:],
        y[48:],
        epochs=3,
        task="multiclass"
    )

    probabilities = predict_probabilities(model, X[48:])

    assert probabilities.shape == (12, 6)
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert len(history["train_loss"]) > 0
    assert np.isfinite(history["val_loss"]).all()

    predictions, confidence, accepted = (
        apply_confidence_threshold(probabilities)
    )

    assert predictions.shape == (12,)
    assert confidence.shape == (12,)
    assert accepted.shape == (12,)


def test_binary_training():
    set_seed(42)

    X = np.random.randn(60, 768).astype(np.float32)
    y = np.tile([0, 1], 30)

    model = build_mlp(output_dim=1)

    model, history = train_model(
        model,
        X[:48],
        y[:48],
        X[48:],
        y[48:],
        epochs=3,
        task="binary"
    )

    probabilities = predict_probabilities(
        model,
        X[48:],
        task="binary"
    )

    assert probabilities.shape == (12, 1)
    assert np.isfinite(probabilities).all()
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    assert len(history["train_loss"]) > 0
    assert np.isfinite(history["val_loss"]).all()

    predictions = apply_binary_threshold(probabilities)

    assert predictions.shape == (12,)
    assert set(predictions).issubset({0, 1})