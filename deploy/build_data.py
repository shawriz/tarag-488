"""Copies the v2 search data into deploy/data/ (run once on the PC, with the project venv).

    .venv\\Scripts\\python.exe deploy\\build_data.py

Reads (never changes):  data/v2/processed/chunks_120.parquet, artifacts_v2/emb_minilm_120.npy,
                        artifacts_v2/field_minilm_time.npy, artifacts_v2/index_minilm_120_hnsw.faiss,
                        results/time_aware_weights.json (v1 weights, the same file the v2 runs used),
                        data/processed/pest_lexicon.json (Bangla pest names)
Writes:                 deploy/data/*
"""
import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "data"


def main():
    OUT.mkdir(exist_ok=True)
    ch = pd.read_parquet(ROOT / "data" / "v2" / "processed" / "chunks_120.parquet")
    rows = ch[["chunk_id", "source_doc", "disease", "time", "text"]].values.tolist()
    (OUT / "chunks.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    copies = {
        ROOT / "artifacts_v2" / "emb_minilm_120.npy": "emb_minilm.npy",
        ROOT / "artifacts_v2" / "field_minilm_time.npy": "field_minilm_time.npy",
        ROOT / "artifacts_v2" / "index_minilm_120_hnsw.faiss": "index_minilm_hnsw.faiss",
        ROOT / "data" / "processed" / "pest_lexicon.json": "pest_lexicon.json",
    }
    for src, name in copies.items():
        shutil.copyfile(src, OUT / name)
    w = json.loads((ROOT / "results" / "time_aware_weights.json").read_text(encoding="utf-8"))
    (OUT / "time_aware_weights.json").write_text(json.dumps({"minilm": w["minilm"]}, indent=1), encoding="utf-8")
    for f in sorted(OUT.iterdir()):
        print(f"{f.name:28s} {f.stat().st_size / 1e6:6.1f} MB")
    print(f"chunks: {len(rows)}")


if __name__ == "__main__":
    main()
