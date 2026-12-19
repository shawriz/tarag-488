"""Step 2: make embeddings and save them (NumPy + Parquet metadata), so indexes can be rebuilt
without encoding again.

Run:  python pipeline/embed.py
Output: artifacts/emb_<model>_<chunk>.npy, artifacts/field_<model>_{disease,time}.npy,
        results/embedding_info.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from pipeline.models import get_model


def encode(model, texts, batch=64):
    return model.encode(list(texts), batch_size=batch, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=True).astype("float32")


def main():
    C.ARTIFACTS.mkdir(exist_ok=True)
    info = {}
    jobs = [("minilm", "120"), ("minilm", "80"), ("bge", "120")]
    for key, chunk in jobs:
        ch = pd.read_parquet(C.PROCESSED / f"chunks_{chunk}.parquet")
        model = get_model(key)
        t = time.perf_counter()
        emb = encode(model, ch.text)
        secs = time.perf_counter() - t
        np.save(C.ARTIFACTS / f"emb_{key}_{chunk}.npy", emb)
        info[f"{key}_{chunk}"] = {"model": C.EMBED_MODELS[key], "chunks": len(ch), "dim": int(emb.shape[1]),
                                  "seconds": round(secs, 1), "normalized": True}
        print(info[f"{key}_{chunk}"])

    # Field vectors for the time-aware re-ranking (one per chunk, same order as chunks_120)
    ch = pd.read_parquet(C.PROCESSED / f"chunks_{C.FINAL_CHUNK}.parquet")
    for key in ("minilm", "bge"):
        model = get_model(key)
        for field in ("disease", "time"):
            uniq = ch[field].unique()
            vecs = encode(model, uniq)
            lookup = dict(zip(uniq, range(len(uniq))))
            np.save(C.ARTIFACTS / f"field_{key}_{field}.npy", vecs[[lookup[v] for v in ch[field]]])
    (C.RESULTS / "embedding_info.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
