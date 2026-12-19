"""v2 step 3a (PC): rebuild chunks, embeddings and FAISS indexes from the v2 English records.

Same code and settings as v1: pipeline/prepare_data.py (normalize + make_chunks: 120 and 80 words, 15 overlap),
pipeline/embed.py (all-MiniLM-L6-v2 and bge-small-en-v1.5), pipeline/build_indexes.py (same HNSW / IVF / PQ
settings from config.py). The v1 scripts are NOT edited: config paths are pointed at the v2 folders in memory.
Same record set as v1: the 13 duplicate records removed in v1 (data/processed/duplicate_map.json) are removed
again, so both versions have the same 6,029 record ids and the same gold ids.
time_aware weights: results/time_aware_weights.json copied unchanged (not tuned again on v2).
Output: data/v2/processed/, artifacts_v2/, results_v2/{dataset_stats,embedding_info,index_build,time_aware_weights}.json
Run:  python v2/s3a_rebuild_v2.py
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v2 import ART_V2, DOCS_EN_V2, PROC_V2, RES_V2, ROOT, use_v2_paths, write_json

C = use_v2_paths()
import pandas as pd                                         # noqa: E402
from pipeline import prepare_data as P                      # noqa: E402


def prepare():
    PROC_V2.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(json.loads(DOCS_EN_V2.read_text(encoding="utf-8")))
    for col in ("doc", "disease", "time", "answer"):
        df[col] = df[col].map(P.normalize)
    stats = {"raw_records": len(df), "blank_disease_names": int((df.disease == "").sum()),
             "blank_time": int((df.time == "").sum()), "blank_answer": int((df.answer == "").sum())}
    df.loc[df.disease == "", "disease"] = "Unknown (name missing in source)"
    df.loc[df.time == "", "time"] = "Not stated"
    df["is_pest"] = df.disease.str.lower().map(lambda s: any(w in s for w in P.PEST_WORDS))
    dup = json.loads((ROOT / "data" / "processed" / "duplicate_map.json").read_text())
    v1_docs = set(pd.read_parquet(ROOT / "data" / "processed" / "documents.parquet").doc)
    df = df[~df.doc.isin(dup)].copy()
    assert set(df.doc) == v1_docs, f"v2 record set differs from v1 ({len(set(df.doc) ^ v1_docs)} ids)"
    stats["removed_as_in_v1_duplicate_map"] = len(dup)
    stats["clean_documents"] = len(df)
    stats["unique_pest_disease_names"] = int(df.disease.str.lower().nunique())
    stats["unique_time_expressions"] = int(df.time.str.lower().nunique())
    wc = df.answer.str.split().str.len()
    stats["answer_words"] = {k: round(float(v), 1) for k, v in wc.describe().items()}
    df.to_parquet(PROC_V2 / "documents.parquet", index=False)
    (PROC_V2 / "duplicate_map.json").write_text(json.dumps(dup, indent=1))
    info = {}
    for name, (size, overlap) in C.CHUNK_SETTINGS.items():
        ch = P.make_chunks(df, size, overlap)
        ch["source"] = "TARAG docs.zh.json, v2 English translation"
        ch.to_parquet(PROC_V2 / f"chunks_{name}.parquet", index=False)
        with open(PROC_V2 / f"chunks_{name}.jsonl", "w", encoding="utf-8") as f:
            for r in ch.to_dict("records"):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        info[name] = {"chunk_words": size, "overlap_words": overlap, "chunks": len(ch),
                      "mean_words_per_chunk": round(float(ch.word_count.mean()), 1)}
    stats["chunks"] = info
    write_json(RES_V2 / "dataset_stats.json", stats)
    print(json.dumps(stats, indent=1))


def main():
    ART_V2.mkdir(exist_ok=True)
    w = RES_V2 / "time_aware_weights.json"
    if not w.exists():
        shutil.copy(ROOT / "results" / "time_aware_weights.json", w)
    print("Step 1/3: cleaning + chunks (120 and 80 words, overlap 15)", flush=True)
    prepare()
    from pipeline import embed, build_indexes
    print("Step 2/3: embeddings (MiniLM + BGE-small). First time the 2 models are downloaded.", flush=True)
    embed.main()
    print("Step 3/3: FAISS indexes", flush=True)
    build_indexes.main()
    print("Rebuild done:", ART_V2)


if __name__ == "__main__":
    main()
