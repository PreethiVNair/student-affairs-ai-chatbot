from src.train_utils import build_mlp


def build_intent_classifier(
    input_dim=768,
    hidden_dim=128,
    num_classes=6,
    dropout=0.3
):
    """Build the MLP intent classification model."""

    return build_mlp(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=num_classes,
        dropout=dropout
    )


if __name__ == "__main__":
    model = build_intent_classifier()

    print("Intent Classifier Architecture:")
    print(model)

    total_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("\nTrainable parameters:", total_params)