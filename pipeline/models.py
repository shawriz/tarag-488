"""Loads the embedding models once and keeps them in memory."""
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

# BGE v1.5 works better when a short instruction is added to the QUERY (not to the documents).
QUERY_PREFIX = {"minilm": "", "bge": "Represent this sentence for searching relevant passages: "}


@lru_cache(maxsize=4)
def get_model(key: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(C.EMBED_MODELS[key], device="cpu")


def embed_queries(key: str, texts, prefix=True):
    import numpy as np
    p = QUERY_PREFIX[key] if prefix else ""
    v = get_model(key).encode([p + t for t in texts], batch_size=64, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
    return v.astype(np.float32)
