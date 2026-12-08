
from src.train_utils import build_mlp


def build_distress_model(
    input_dim=768,
    hidden_dim=128,
    dropout=0.3
):
    """
    Build the binary distress classification model.

    Input:
        768-dimensional DistilBERT embeddings

    Output:
        One logit representing possible distress.
    """

    model = build_mlp(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=1,
        dropout=dropout
    )

    return model
