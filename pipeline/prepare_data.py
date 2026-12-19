"""Step 1: clean the TARAG English records, remove exact and near duplicates, and make chunks.

Run:  python pipeline/prepare_data.py
Output: data/processed/  (documents.parquet, chunks_80.*, chunks_120.*, duplicate_map.json)
        results/dataset_stats.json, results/chunking.json
"""
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd
from datasketch import MinHash, MinHashLSH

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C


def normalize(text: str) -> str:
    """Unicode NFKC, remove control characters and markup, collapse whitespace."""
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = re.sub(r"<[^>]+>", " ", text)                 # markup (none found, kept for safety)
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C" or ch in "\n\t")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def shingles(text: str, n: int = 3):
    words = re.findall(r"\w+", text.lower())
    if len(words) < n:
        return {" ".join(words)}
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def make_chunks(docs: pd.DataFrame, size: int, overlap: int) -> pd.DataFrame:
    """Same method as the team notebook: word windows over the answer,
    and every chunk keeps the pest/disease name and the time so it can be cited."""
    rows = []
    for d in docs.itertuples():
        words = d.answer.split()
        start, n = 0, 0
        while start < len(words):
            end = min(start + size, len(words))
            part = " ".join(words[start:end])
            rows.append({
                "chunk_id": f"{d.doc}_chunk_{n}",
                "source_doc": d.doc,
                "disease": d.disease,
                "time": d.time,
                "text": f"Disease: {d.disease}\nTime/Stage: {d.time}\nAnswer: {part}",
                "word_count": len(part.split()),
                "source": "TARAG docs.en.json (Liu et al., 2026)",
                "category": "pest" if d.is_pest else "disease",
            })
            n += 1
            if end == len(words):
                break
            start = end - overlap
    return pd.DataFrame(rows)


PEST_WORDS = ("moth", "mite", "aphid", "beetle", "borer", "worm", "bug", "fly", "weevil", "thrip",
              "louse", "scale", "hopper", "caterpillar", "larva", "locust", "cricket", "spodoptera",
              "snail", "slug", "midge", "psylla", "sawfly", "cicada", "termite", "nematode", "whitefly")


def main():
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    raw = json.loads(C.DOCS_FILE.read_text(encoding="utf-8"))
    df = pd.DataFrame(raw)
    stats = {"raw_records": len(df)}

    # 1. Cleaning and normalisation
    for col in ("doc", "disease", "time", "answer"):
        df[col] = df[col].map(normalize)
    stats["blank_disease_names"] = int((df.disease == "").sum())
    stats["blank_time"] = int((df.time == "").sum())
    stats["blank_answer"] = int((df.answer == "").sum())
    df.loc[df.disease == "", "disease"] = "Unknown (name missing in source)"
    df.loc[df.time == "", "time"] = "Not stated"
    df = df[df.answer != ""].copy()
    df["is_pest"] = df.disease.str.lower().map(lambda s: any(w in s for w in PEST_WORDS))

    # 2. Exact duplicates: same disease + time + answer after lower-casing
    key = (df.disease.str.lower() + "|" + df.time.str.lower() + "|" + df.answer.str.lower())
    df["hash"] = key.map(lambda s: hashlib.md5(s.encode()).hexdigest())
    first = df.groupby("hash").doc.first()
    dup_map = {}
    exact = df[df.duplicated("hash")]
    for d in exact.itertuples():
        dup_map[d.doc] = first[d.hash]
    df = df.drop_duplicates("hash").copy()
    stats["exact_duplicates_removed"] = len(exact)

    # 3. Near duplicates: MinHash + LSH on word 3-shingles of the answer text,
    #    confirmed with the true Jaccard score (removes LSH false positives).
    #    A pair is only removed when the pest/disease name AND the time are also the same.
    #    The same advice text under another pest or another month is NOT removed, because
    #    the time-aware queries need that record (see results/near_duplicates_kept.json).
    lsh = MinHashLSH(threshold=C.NEAR_DUP_THRESHOLD, num_perm=128)
    sh, mh = {}, {}
    meta = {d.doc: (d.disease.lower(), d.time.lower()) for d in df.itertuples()}
    for d in df.itertuples():
        s = shingles(d.answer)
        m = MinHash(num_perm=128)
        for x in s:
            m.update(x.encode())
        sh[d.doc], mh[d.doc] = s, m
    near, kept, kept_pairs = [], [], 0
    for doc in df.doc:
        sim = [h for h in lsh.query(mh[doc])
               if len(sh[doc] & sh[h]) / len(sh[doc] | sh[h]) >= C.NEAR_DUP_THRESHOLD]
        hits = [h for h in sim if meta[h] == meta[doc]]
        kept_pairs += len(sim) - len(hits)
        if hits:
            dup_map[doc] = hits[0]
            near.append({"removed": doc, "kept": hits[0],
                         "jaccard": round(len(sh[doc] & sh[hits[0]]) / len(sh[doc] | sh[hits[0]]), 3)})
        else:
            lsh.insert(doc, mh[doc])
            kept.append(doc)
    df = df[df.doc.isin(kept)].copy()
    stats["near_duplicates_removed"] = len(near)
    stats["near_duplicate_text_kept_because_pest_or_time_differs"] = kept_pairs
    stats["clean_documents"] = len(df)
    stats["same_answer_text_different_pest_or_time"] = int(df.answer.str.lower().duplicated().sum())

    # 4. Simple descriptive statistics for the dataset report
    wc = df.answer.str.split().str.len()
    stats["answer_words"] = {k: round(float(v), 1) for k, v in wc.describe().items()}
    stats["unique_pest_disease_names"] = int(df.disease.str.lower().nunique())
    stats["unique_time_expressions"] = int(df.time.str.lower().nunique())
    stats["records_tagged_pest_by_keyword"] = int(df.is_pest.sum())
    stats["top_names"] = df.disease.value_counts().head(10).to_dict()

    df.drop(columns=["hash"]).to_parquet(C.PROCESSED / "documents.parquet", index=False)
    (C.PROCESSED / "duplicate_map.json").write_text(json.dumps(dup_map, indent=1))
    (C.RESULTS / "near_duplicates.json").write_text(json.dumps(near, indent=1))

    # 5. Chunking with two settings (team experiment: 80 vs 120 words, overlap 15)
    chunk_info = {}
    for name, (size, overlap) in C.CHUNK_SETTINGS.items():
        ch = make_chunks(df, size, overlap)
        ch.to_parquet(C.PROCESSED / f"chunks_{name}.parquet", index=False)
        with open(C.PROCESSED / f"chunks_{name}.jsonl", "w", encoding="utf-8") as f:
            for r in ch.to_dict("records"):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        per_doc = ch.groupby("source_doc").size()
        chunk_info[name] = {"chunk_words": size, "overlap_words": overlap, "chunks": len(ch),
                            "documents": int(per_doc.size),
                            "documents_split_into_2plus_chunks": int((per_doc > 1).sum()),
                            "mean_words_per_chunk": round(float(ch.word_count.mean()), 1)}
    stats["chunks"] = chunk_info
    (C.RESULTS / "dataset_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps(stats, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
