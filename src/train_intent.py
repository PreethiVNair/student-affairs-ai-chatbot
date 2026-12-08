from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.embeddings import embed_texts
from src.intent_classifier import build_intent_classifier
from src.train_utils import (
    set_seed,
    train_model,
    predict_probabilities,
    calculate_metrics
)
from copy import deepcopy

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import json
import joblib

# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "intent_dataset.csv"
PARAMS_PATH = ROOT / "params.yaml"
REPORTS_DIR = ROOT / "reports"


def load_dataset():
    """Load the prepared intent classification dataset."""

    df = pd.read_csv(DATA_PATH)

    print("Dataset shape:", df.shape)
    print("Number of intents:", df["intent"].nunique())
    print("Number of seed groups:", df["seed_id"].nunique())

    return df


def create_cv_splits(df, seed):
    """Create five stratified folds without seed-group leakage."""

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed
    )

    splits = list(
        cv.split(
            df["query"],
            df["intent"],
            groups=df["seed_id"]
        )
    )

    for fold, (train_idx, val_idx) in enumerate(splits, start=1):

        train_groups = set(df.iloc[train_idx]["seed_id"])
        val_groups = set(df.iloc[val_idx]["seed_id"])

        overlap = train_groups.intersection(val_groups)

        print(f"\nFold {fold}")
        print("Training samples:", len(train_idx))
        print("Validation samples:", len(val_idx))
        print("Overlapping seed groups:", len(overlap))

        assert len(overlap) == 0, "Seed group leakage detected"

    return splits


def train_baseline(df, splits, seed):
    """Evaluate TF-IDF and Logistic Regression using grouped CV."""

    X = df["query"].to_numpy()
    y = df["intent"].to_numpy()

    fold_results = []
    oof_predictions = np.empty(len(df), dtype=object)

    for fold, (train_idx, val_idx) in enumerate(splits, start=1):

        X_train = X[train_idx]
        X_val = X[val_idx]

        y_train = y[train_idx]
        y_val = y[val_idx]

        # Fit TF-IDF only on training data
        model = Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                lowercase=True
            )),

            ("classifier", LogisticRegression(
                max_iter=1000,
                random_state=seed,
                class_weight="balanced"
            ))
        ])

        # Train the baseline model
        model.fit(X_train, y_train)

        # Generate validation predictions
        predictions = model.predict(X_val)

        # Store out-of-fold predictions
        oof_predictions[val_idx] = predictions

        # Calculate evaluation metrics
        metrics = {
            "fold": fold,
            "accuracy": accuracy_score(y_val, predictions),

            "precision": precision_score(
                y_val,
                predictions,
                average="macro",
                zero_division=0
            ),

            "recall": recall_score(
                y_val,
                predictions,
                average="macro",
                zero_division=0
            ),

            "f1": f1_score(
                y_val,
                predictions,
                average="macro",
                zero_division=0
            )
        }

        fold_results.append(metrics)

        print(f"\nBaseline - Fold {fold}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Macro Precision: {metrics['precision']:.4f}")
        print(f"Macro Recall: {metrics['recall']:.4f}")
        print(f"Macro F1: {metrics['f1']:.4f}")

    results_df = pd.DataFrame(fold_results)

    print("\nLogistic Regression - Cross-Validation Summary")

    for metric in ["accuracy", "precision", "recall", "f1"]:

        mean = results_df[metric].mean()
        std = results_df[metric].std()

        print(f"{metric}: {mean:.4f} +/- {std:.4f}")

    return results_df, oof_predictions


def create_inner_split(df, train_idx, seed):
    """Create a separate grouped split for early stopping."""

    train_df = df.iloc[train_idx]

    inner_cv = StratifiedGroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=seed
    )

    inner_train, inner_val = next(
        inner_cv.split(
            train_df["query"],
            train_df["intent"],
            groups=train_df["seed_id"]
        )
    )

    inner_train_idx = train_idx[inner_train]
    inner_val_idx = train_idx[inner_val]

    train_groups = set(
        df.iloc[inner_train_idx]["seed_id"]
    )

    val_groups = set(
        df.iloc[inner_val_idx]["seed_id"]
    )

    assert train_groups.isdisjoint(val_groups), (
        "Inner seed group leakage detected"
    )

    return inner_train_idx, inner_val_idx


def train_mlp_cv(df, splits, params, embeddings=None):
    """Evaluate the DistilBERT MLP using grouped cross-validation."""

    seed = params["seed"]
    config = params["intent"]

    # Generate embeddings only when they are not provided
    if embeddings is None:

        print("\nGenerating DistilBERT embeddings...")

        X = embed_texts(
            df["query"].tolist(),
            batch_size=config["batch_size"],
            max_length=config["max_length"]
        )

    else:

        X = embeddings

        print("\nReusing cached DistilBERT embeddings...")

    # Encode intent labels
    labels = sorted(df["intent"].unique())

    label_to_id = {
        label: index
        for index, label in enumerate(labels)
    }

    y = df["intent"].map(label_to_id).to_numpy()

    print("Embedding shape:", X.shape)
    print("Label mapping:", label_to_id)

    fold_results = []
    fold_histories = []

    # Store out-of-fold probabilities
    oof_probabilities = np.zeros(
        (len(df), len(labels)),
        dtype=np.float32
    )

    for fold, (train_idx, val_idx) in enumerate(
        splits, start=1
    ):

        print(f"\nTraining MLP - Fold {fold}")

        # Separate validation data for early stopping
        inner_train_idx, inner_val_idx = create_inner_split(
            df, train_idx, seed
        )

        # Calculate balanced weights using inner training data
        class_weights = compute_class_weight(
            class_weight="balanced",
            classes=np.arange(len(labels)),
            y=y[inner_train_idx]
        )

        print(
            "Class weights:",
            dict(zip(labels, class_weights.round(4).tolist()))
        )

        # Initialize a fresh model for each fold
        set_seed(seed)

        model = build_intent_classifier(
            input_dim=X.shape[1],
            hidden_dim=config["hidden_dim"],
            num_classes=len(labels),
            dropout=config["dropout"]
        )

        # Train using weighted CrossEntropyLoss
        model, history = train_model(
            model,
            X[inner_train_idx],
            y[inner_train_idx],
            X[inner_val_idx],
            y[inner_val_idx],
            learning_rate=config["learning_rate"],
            epochs=config["epochs"],
            batch_size=config["batch_size"],
            patience=5,
            task="multiclass",
            seed=seed,
            class_weights=class_weights
        )

        # Evaluate using independent outer validation data
        probabilities = predict_probabilities(
            model,
            X[val_idx],
            task="multiclass"
        )

        predictions = np.argmax(probabilities, axis=1)

        oof_probabilities[val_idx] = probabilities

        metrics = calculate_metrics(
            y[val_idx],
            predictions,
            labels=list(range(len(labels)))
        )

        metrics["fold"] = fold
        metrics["best_epoch"] = history["best_epoch"]

        fold_results.append(metrics)
        fold_histories.append(history)

        print("Epochs completed:", len(history["train_loss"]))
        print("Best epoch:", history["best_epoch"])
        print(
            "Best validation loss:",
            history["best_val_loss"]
        )

        for name in [
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1"
        ]:
            print(f"{name}: {metrics[name]:.4f}")

    results_df = pd.DataFrame(fold_results)

    print("\nDistilBERT + MLP - Cross-Validation Summary")

    for metric in [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1"
    ]:

        mean = results_df[metric].mean()
        std = results_df[metric].std()

        print(f"{metric}: {mean:.4f} +/- {std:.4f}")

    return (
        results_df,
        oof_probabilities,
        fold_histories,
        labels
    )
    
def tune_mlp(df, splits, params):
    """Compare MLP hyperparameters using grouped cross-validation."""

    config = params["intent"]

    # Generate frozen embeddings once for all experiments
    print("\nGenerating embeddings for hyperparameter tuning...")

    embeddings = embed_texts(
        df["query"].tolist(),
        batch_size=config["batch_size"],
        max_length=config["max_length"]
    )

    # Selected hyperparameter combinations
    experiments = [
        {
            "learning_rate": 0.001,
            "dropout": 0.3,
            "epochs": 40
        },
        {
            "learning_rate": 0.0005,
            "dropout": 0.3,
            "epochs": 60
        },
        {
            "learning_rate": 0.001,
            "dropout": 0.2,
            "epochs": 40
        },
        {
            "learning_rate": 0.001,
            "dropout": 0.4,
            "epochs": 40
        },
        {
            "learning_rate": 0.001,
            "dropout": 0.3,
            "epochs": 60
        }
    ]

    tuning_results = []

    best_score = -float("inf")
    best_params = None
    best_outputs = None

    for experiment_id, experiment in enumerate(
        experiments, start=1
    ):

        print("\n" + "=" * 60)
        print(f"Hyperparameter Experiment {experiment_id}")
        print(experiment)
        print("=" * 60)

        # Preserve the original configuration
        experiment_params = deepcopy(params)

        experiment_params["intent"].update(experiment)

        # Evaluate the current configuration
        results, probabilities, histories, labels = train_mlp_cv(
            df,
            splits,
            experiment_params,
            embeddings=embeddings
        )

        mean_f1 = results["macro_f1"].mean()

        tuning_results.append({
            "experiment": experiment_id,
            **experiment,
            "accuracy": results["accuracy"].mean(),
            "macro_precision": results["macro_precision"].mean(),
            "macro_recall": results["macro_recall"].mean(),
            "macro_f1": mean_f1,
            "macro_f1_std": results["macro_f1"].std()
        })

        # Select the configuration with the highest macro F1
        if mean_f1 > best_score:

            best_score = mean_f1
            best_params = deepcopy(experiment_params)

            best_outputs = (
                results,
                probabilities,
                histories,
                labels
            )

    # Compare all experiments
    tuning_df = pd.DataFrame(tuning_results)

    tuning_df = tuning_df.sort_values(
        "macro_f1",
        ascending=False
    ).reset_index(drop=True)

    print("\nHyperparameter Tuning Results")
    print(tuning_df.round(4).to_string(index=False))

    print("\nBest Hyperparameters:")
    print(best_params["intent"])

    print(f"\nBest Mean Macro F1: {best_score:.4f}")

    return tuning_df, best_params, best_outputs


def evaluate_confidence_thresholds(df, probabilities, labels):
    """Evaluate confidence thresholds using out-of-fold predictions."""

    y_true = df["intent"].to_numpy()

    predicted_ids = np.argmax(probabilities, axis=1)
    predictions = np.array(labels)[predicted_ids]

    confidence = np.max(probabilities, axis=1)

    thresholds = [
        0.40, 0.45, 0.50, 0.55, 0.60,
        0.65, 0.70, 0.75, 0.80, 0.85, 0.90
    ]

    results = []

    out_of_scope = y_true == "out_of_scope"
    supported = ~out_of_scope

    for threshold in thresholds:

        # Accept predictions above the confidence threshold
        accepted = confidence >= threshold

        # Refer unsupported or low-confidence questions
        routed = accepted & (predictions != "out_of_scope")

        coverage = accepted.mean()

        accepted_accuracy = (
            (predictions[accepted] == y_true[accepted]).mean()
            if accepted.any()
            else 0.0
        )

        supported_coverage = routed[supported].mean()

        out_of_scope_rejection = (
            (~routed[out_of_scope]).mean()
        )

        correct_routing_rate = (
            (routed[supported] &
             (predictions[supported] == y_true[supported])).mean()
        )

        results.append({
            "threshold": threshold,
            "coverage": coverage,
            "accepted_accuracy": accepted_accuracy,
            "supported_coverage": supported_coverage,
            "out_of_scope_rejection": out_of_scope_rejection,
            "correct_routing_rate": correct_routing_rate,
            "low_confidence_count": int((~accepted).sum())
        })

    threshold_df = pd.DataFrame(results)

    print("\nConfidence Threshold Evaluation")
    print(threshold_df.round(4).to_string(index=False))

    return threshold_df


def train_final_model(df, params, cv_results):
    """Train the final intent classifier on all development data."""

    seed = params["seed"]
    config = params["intent"]

    set_seed(seed)

    print("\nTraining Final Intent Model")

    # Generate embeddings for the complete development dataset
    X = embed_texts(
        df["query"].tolist(),
        batch_size=config["batch_size"],
        max_length=config["max_length"]
    )

    # Create the label mapping
    labels = sorted(df["intent"].unique())

    label_to_id = {
        label: index
        for index, label in enumerate(labels)
    }

    y = df["intent"].map(label_to_id).to_numpy()

    # Select the median best epoch from cross-validation
    final_epochs = max(
        1, int(np.median(cv_results["best_epoch"]))
    )

    # Calculate class weights using all development samples
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(labels)),
        y=y
    )

    # Convert data into PyTorch tensors
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)

    weights_tensor = torch.tensor(
        class_weights,
        dtype=torch.float32
    )

    # Create training batches
    dataset = TensorDataset(X_tensor, y_tensor)

    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed)
    )

    # Build the selected MLP architecture
    model = build_intent_classifier(
        input_dim=X.shape[1],
        hidden_dim=config["hidden_dim"],
        num_classes=len(labels),
        dropout=config["dropout"]
    )

    criterion = nn.CrossEntropyLoss(
        weight=weights_tensor
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["learning_rate"]
    )

    history = []

    print("Training samples:", len(df))
    print("Final training epochs:", final_epochs)
    print("Label mapping:", label_to_id)

    print(
        "Class weights:",
        dict(zip(labels, class_weights.round(4).tolist()))
    )

    # Train the final model
    for epoch in range(final_epochs):

        model.train()

        total_loss = 0.0
        total_weight = 0.0

        for X_batch, y_batch in loader:

            optimizer.zero_grad()

            logits = model(X_batch)

            loss = criterion(logits, y_batch)

            loss.backward()

            optimizer.step()

            batch_weight = weights_tensor[y_batch].sum().item()

            total_loss += loss.item() * batch_weight
            total_weight += batch_weight

        epoch_loss = total_loss / total_weight

        history.append(epoch_loss)

        print(
            f"Epoch {epoch + 1}/{final_epochs} "
            f"- Training Loss: {epoch_loss:.4f}"
        )

    model.eval()

    print("\nFinal intent model trained successfully.")

    return model, labels, history, final_epochs

def save_intent_model(model, labels, params, final_epochs):
    """Save trained intent model weights and inference metadata."""

    model_dir = ROOT / "model" / "intent"

    model_dir.mkdir(parents=True, exist_ok=True)

    config = params["intent"]

    # Save trained PyTorch weights
    weights_path = model_dir / "intent_model.pt"

    torch.save(model.state_dict(), weights_path)

    # Save label mapping
    label_to_id = {
        label: index
        for index, label in enumerate(labels)
    }

    labels_path = model_dir / "labels.json"

    with open(labels_path, "w", encoding="utf-8") as file:
        json.dump(label_to_id, file, indent=4)

    # Save model configuration and encoder information
    metadata = {
        "model_type": "DistilBERT + MLP",
        "encoder_model_id": params["encoder"]["model_id"],
        "encoder_revision": params["encoder"]["revision"],
        "pooling": "masked_mean",
        "input_dim": 768,
        "hidden_dim": config["hidden_dim"],
        "num_classes": len(labels),
        "dropout": config["dropout"],
        "learning_rate": config["learning_rate"],
        "max_length": config["max_length"],
        "batch_size": config["batch_size"],
        "max_epochs": config["epochs"],
        "final_epochs": final_epochs,
        "confidence_threshold": config["conf_min"],
        "class_weighting": "balanced",
        "seed": params["seed"]
    }

    metadata_path = model_dir / "metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nIntent Model Artifacts Saved")
    print("Model weights:", weights_path)
    print("Label mapping:", labels_path)
    print("Metadata:", metadata_path)
    
def train_and_save_final_baseline(df, seed):
    """Train and save the final Logistic Regression baseline."""

    print("\nTraining Final Logistic Regression Baseline")

    X = df["query"].to_numpy()
    y = df["intent"].to_numpy()

    baseline_model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                lowercase=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=seed,
                class_weight="balanced"
            )
        )
    ])

    # Train using the entire development dataset
    baseline_model.fit(X, y)

    # Create the model directory
    model_dir = ROOT / "model" / "intent"
    model_dir.mkdir(parents=True, exist_ok=True)

    # Save the complete TF-IDF and classifier pipeline
    baseline_path = (
        model_dir / "baseline_logistic_regression.joblib"
    )

    joblib.dump(baseline_model, baseline_path)

    print("Training samples:", len(df))
    print("Final baseline trained successfully.")
    print("Baseline model saved:", baseline_path)

    return baseline_model
    
    
def save_evaluation_reports(
    df,
    baseline_results,
    baseline_predictions,
    mlp_results,
    mlp_probabilities,
    mlp_histories,
    intent_labels,
    tuning_results,
    threshold_results,
    final_history,
    final_epochs,
    best_params
):
    """Save intent classification evaluation results."""

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Save cross-validation results
    baseline_results.to_csv(
        REPORTS_DIR / "intent_baseline_cv.csv",
        index=False
    )

    mlp_results.to_csv(
        REPORTS_DIR / "intent_mlp_cv.csv",
        index=False
    )

    # Save hyperparameter tuning results
    tuning_results.to_csv(
        REPORTS_DIR / "intent_tuning.csv",
        index=False
    )

    # Save confidence threshold results
    threshold_results.to_csv(
        REPORTS_DIR / "intent_thresholds.csv",
        index=False
    )

    # Generate MLP predictions and confidence scores
    mlp_predictions = np.array(intent_labels)[
        np.argmax(mlp_probabilities, axis=1)
    ]

    confidence_scores = np.max(
        mlp_probabilities,
        axis=1
    )

    # Save out-of-fold predictions
    predictions_df = df[
        ["query", "intent", "seed_id"]
    ].copy()

    predictions_df = predictions_df.rename(
        columns={"intent": "actual_intent"}
    )

    predictions_df["baseline_prediction"] = (
        baseline_predictions
    )

    predictions_df["mlp_prediction"] = (
        mlp_predictions
    )

    predictions_df["mlp_confidence"] = (
        confidence_scores
    )

    predictions_df["mlp_correct"] = (
        predictions_df["actual_intent"]
        == predictions_df["mlp_prediction"]
    )

    predictions_df.to_csv(
        REPORTS_DIR / "intent_oof_predictions.csv",
        index=False
    )

    # Save confusion matrices
    baseline_matrix = confusion_matrix(
        df["intent"],
        baseline_predictions,
        labels=intent_labels
    )

    mlp_matrix = confusion_matrix(
        df["intent"],
        mlp_predictions,
        labels=intent_labels
    )

    pd.DataFrame(
        baseline_matrix,
        index=intent_labels,
        columns=intent_labels
    ).to_csv(
        REPORTS_DIR / "intent_baseline_confusion.csv"
    )

    pd.DataFrame(
        mlp_matrix,
        index=intent_labels,
        columns=intent_labels
    ).to_csv(
        REPORTS_DIR / "intent_mlp_confusion.csv"
    )

    # Save training histories
    training_history = {
        "cv_fold_histories": mlp_histories,
        "final_training_loss": final_history,
        "final_epochs": final_epochs
    }

    with open(
        REPORTS_DIR / "intent_training_history.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            training_history,
            file,
            indent=4
        )
        
    # Summarize cross-validation metrics
    baseline_summary = {}

    for metric in [
        "accuracy", "precision", "recall", "f1"
    ]:
        baseline_summary[metric] = {
            "mean": float(
                baseline_results[metric].mean()
            ),
            "std": float(
                baseline_results[metric].std()
            )
        }

    mlp_summary = {}

    for metric in [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1"
    ]:
        mlp_summary[metric] = {
            "mean": float(
                mlp_results[metric].mean()
            ),
            "std": float(
                mlp_results[metric].std()
            )
        }

    # Prepare overall evaluation metrics
    metrics = {
        "evaluation_type": "development_cross_validation",
        "dataset_size": int(len(df)),
        "number_of_classes": int(len(intent_labels)),
        "number_of_seed_groups": int(
            df["seed_id"].nunique()
        ),
        "number_of_folds": int(len(mlp_results)),
        "random_seed": best_params["seed"],

        "baseline": {
            "model": "TF-IDF + Logistic Regression",
            "averaging": "macro",
            "cross_validation": baseline_summary
        },

        "intent_classifier": {
            "model": "DistilBERT + MLP",
            "cross_validation": mlp_summary,
            "class_weighting": "balanced",
            "hyperparameters": best_params["intent"],
            "final_training_epochs": final_epochs,
            "initial_training_loss": float(
                final_history[0]
            ),
            "final_training_loss": float(
                final_history[-1]
            )
        },

        "confidence_threshold": float(
            best_params["intent"]["conf_min"]
        ),

        "heldout_evaluation": {
            "status": "pending"
        }
    }

    # Save overall metrics
    with open(
        REPORTS_DIR / "intent_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\nIntent evaluation reports saved successfully.")


def main():
    """Run the intent classification training pipeline."""

    # Load project configuration
    with open(PARAMS_PATH, "r", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    seed = params["seed"]

    # Load the intent dataset
    df = load_dataset()

    print("Random seed:", seed)

    # Create grouped cross-validation splits
    splits = create_cv_splits(df, seed)

    # Train and evaluate Logistic Regression baseline
    baseline_results, baseline_predictions = train_baseline(
        df, splits, seed
    )

    # Display baseline classification report
    print("\nBaseline Classification Report")

    print(
        classification_report(
            df["intent"].to_numpy(),
            baseline_predictions,
            digits=4,
            zero_division=0
        )
    )

    # Display baseline confusion matrix
    print("\nBaseline Confusion Matrix")

    labels = sorted(df["intent"].unique())

    matrix = confusion_matrix(
        df["intent"],
        baseline_predictions,
        labels=labels
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )

    print(matrix_df.to_string())

    # Perform hyperparameter tuning
    tuning_results, best_params, best_outputs = tune_mlp(
        df, splits, params
    )

    # Retrieve the best model evaluation results
    (
        mlp_results,
        mlp_probabilities,
        mlp_histories,
        intent_labels
    ) = best_outputs

    # Convert predicted probabilities into intent labels
    mlp_predictions = np.array(intent_labels)[
        np.argmax(mlp_probabilities, axis=1)
    ]

    # Display MLP classification report
    print("\nMLP Classification Report")

    print(
        classification_report(
            df["intent"].to_numpy(),
            mlp_predictions,
            labels=intent_labels,
            digits=4,
            zero_division=0
        )
    )

    # Display MLP confusion matrix
    print("\nMLP Confusion Matrix")

    mlp_matrix = confusion_matrix(
        df["intent"],
        mlp_predictions,
        labels=intent_labels
    )

    mlp_matrix_df = pd.DataFrame(
        mlp_matrix,
        index=intent_labels,
        columns=intent_labels
    )

    print(mlp_matrix_df.to_string())

    # Evaluate confidence thresholds using development predictions
    threshold_results = evaluate_confidence_thresholds(
        df,
        mlp_probabilities,
        intent_labels
    )
    
    # Train the final intent classification model
    (
        final_model,
        final_labels,
        final_history,
        final_epochs
    ) = train_final_model(
        df,
        best_params,
        mlp_results
    )
    
    # Save the final trained model and metadata
    save_intent_model(
        final_model,
        final_labels,
        best_params,
        final_epochs
    )
    
    # Train and save the final Logistic Regression baseline
    train_and_save_final_baseline(
        df,
        seed
    )

    # Save all evaluation reports
    save_evaluation_reports(
        df=df,
        baseline_results=baseline_results,
        baseline_predictions=baseline_predictions,
        mlp_results=mlp_results,
        mlp_probabilities=mlp_probabilities,
        mlp_histories=mlp_histories,
        intent_labels=intent_labels,
        tuning_results=tuning_results,
        threshold_results=threshold_results,
        final_history=final_history,
        final_epochs=final_epochs,
        best_params=best_params
    )

    print("\n" + "=" * 60)
    print("Intent classification pipeline completed successfully.")
    print("=" * 60)
    

if __name__ == "__main__":
    main()
