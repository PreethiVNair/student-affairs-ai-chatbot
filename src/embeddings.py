from pathlib import Path
from functools import lru_cache

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


ROOT_DIR = Path(__file__).resolve().parents[1]
ENCODER_DIR = ROOT_DIR / "model" / "encoder"


@lru_cache(maxsize=1)
def load_encoder():
    """Load the shared frozen encoder and tokenizer."""

    if not ENCODER_DIR.exists():
        raise FileNotFoundError(
            "Encoder not found. Run python -m src.fetch_encoder first."
        )

    tokenizer = AutoTokenizer.from_pretrained(
        ENCODER_DIR,
        local_files_only=True
    )

    model = AutoModel.from_pretrained(
        ENCODER_DIR,
        local_files_only=True
    )

    model.requires_grad_(False)
    model.eval()

    return tokenizer, model


def masked_mean_pooling(last_hidden_state, attention_mask):
    """Average token embeddings while excluding padding tokens."""

    mask = attention_mask.unsqueeze(-1).to(
        last_hidden_state.dtype
    )

    summed = (last_hidden_state * mask).sum(dim=1)

    counts = mask.sum(dim=1).clamp(min=1e-9)

    return summed / counts


def embed_texts(texts, batch_size=32, max_length=128):
    """Convert a collection of texts into 768-dimensional embeddings."""

    if isinstance(texts, str):
        texts = [texts]

    texts = list(texts)

    if batch_size <= 0 or max_length <= 0:
        raise ValueError("Batch size and max length must be positive.")

    if any(
        not isinstance(text, str) or not text.strip()
        for text in texts
    ):
        raise ValueError("All input texts must be non-empty strings.")

    if not texts:
        return np.empty((0, 768), dtype=np.float32)

    tokenizer, model = load_encoder()

    embeddings = []

    with torch.no_grad():
        for start in range(0, len(texts), batch_size):

            batch = texts[start:start + batch_size]

            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt"
            )

            outputs = model(**inputs)

            pooled = masked_mean_pooling(
                outputs.last_hidden_state,
                inputs["attention_mask"]
            )

            embeddings.append(pooled.cpu().numpy())

    return np.concatenate(embeddings, axis=0)


if __name__ == "__main__":

    sample_queries = [
        "How do I pay my tuition fees?",
        "Where can I find my timetable?",
        "I need help with financial aid."
    ]

    vectors = embed_texts(sample_queries)

    print("Number of queries:", len(sample_queries))
    print("Embedding shape:", vectors.shape)
    print("Data type:", vectors.dtype)
    print("All values finite:", np.isfinite(vectors).all())
    print("First 5 embedding values:", vectors[0][:5])
    
    