"""Step 3: build all FAISS indexes from the saved embeddings and save them to artifacts/.

Metric: inner product on L2-normalised vectors (= cosine similarity).
Run:  python pipeline/build_indexes.py
"""
import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from pipeline.retriever import build_index

faiss.omp_set_num_threads(1)   # fair timing, same as a small server


def main():
    info = {}
    for model, chunk, kinds in [("minilm", "120", C.INDEX_TYPES), ("bge", "120", C.INDEX_TYPES),
                                ("minilm", "80", ["flat", "hnsw"])]:
        emb = np.load(C.ARTIFACTS / f"emb_{model}_{chunk}.npy")
        for kind in kinds:
            t = time.perf_counter()
            idx = build_index(kind, emb)
            secs = time.perf_counter() - t
            path = C.ARTIFACTS / f"index_{model}_{chunk}_{kind}.faiss"
            faiss.write_index(idx, str(path))
            info[f"{model}_{chunk}_{kind}"] = {"vectors": int(idx.ntotal), "build_seconds": round(secs, 3),
                                               "size_mb": round(path.stat().st_size / 2**20, 2)}
            print(f"{model}_{chunk}_{kind}", info[f"{model}_{chunk}_{kind}"])
    (C.RESULTS / "index_build.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
