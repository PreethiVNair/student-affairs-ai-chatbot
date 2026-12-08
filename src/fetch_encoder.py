from pathlib import Path

import yaml
from huggingface_hub import HfApi
from transformers import AutoModel, AutoTokenizer


ROOT_DIR = Path(__file__).resolve().parents[1]
PARAMS_PATH = ROOT_DIR / "params.yaml"
ENCODER_DIR = ROOT_DIR / "model" / "encoder"


def fetch_encoder():
    # Load encoder configuration
    with PARAMS_PATH.open("r", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    model_id = params["encoder"]["model_id"]
    revision = params["encoder"]["revision"]

    # Resolve the exact model revision
    api = HfApi()
    model_info = api.model_info(model_id, revision=revision)
    resolved_revision = model_info.sha

    print(f"Model: {model_id}")
    print(f"Resolved revision: {resolved_revision}")

    # Download tokenizer and pretrained model
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=resolved_revision
    )

    model = AutoModel.from_pretrained(
        model_id,
        revision=resolved_revision
    )

    # Freeze encoder parameters
    for parameter in model.parameters():
        parameter.requires_grad = False

    model.eval()

    # Save encoder and tokenizer locally
    ENCODER_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer.save_pretrained(ENCODER_DIR)
    model.save_pretrained(ENCODER_DIR)

    # Save model metadata
    metadata = {
        "model_id": model_id,
        "revision": resolved_revision,
        "embedding_dim": model.config.hidden_size,
        "pooling": "masked_mean"
    }

    with (ENCODER_DIR / "encoder_metadata.yaml").open(
        "w", encoding="utf-8"
    ) as file:
        yaml.safe_dump(metadata, file, sort_keys=False)

    print(f"Encoder saved to: {ENCODER_DIR}")
    print(f"Embedding dimension: {model.config.hidden_size}")
    print("Encoder setup completed successfully.")


if __name__ == "__main__":
    fetch_encoder()