"""v2 step 3b (PC): OFFICIAL TARAG retrieval on the 160 v2 lab questions over the v2 records.

Unchanged from v1 (official_tarag/run_official_retrieval.py): Stage-0 parser = the official Chinese prompt,
Groq openai/gpt-oss-20b, temperature 0.1, max_tokens 800, reasoning low; Stage 1 BM25 top-100 on the disease
field; Stage 2 BGE-M3 stage re-rank, top-10 (official_tarag/retriever.py, unchanged).
Only difference: the parse loop stops cleanly at the Groq daily limit (exit code 2) instead of caching an
empty parse, and a NEW cache is used: results_v2/official_parse_cache_v2.json.
BGE-M3 is read from models/bge-m3; if that folder is missing it is downloaded once from Hugging Face (2.3 GB).
Output: results_v2/official_retrieval_lab_big_160_v2.json
Run:  python v2/s3b_official_v2.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v2 import DATA_V2, RES_V2, ROOT, DailyLimit, groq_chat, groq_client, read_json, use_v2_paths, write_json

C = use_v2_paths()
import pandas as pd                                                     # noqa: E402
from official_tarag import run_official_retrieval as OFF                # noqa: E402
from official_tarag.retriever import TimeAwareRetriever                 # noqa: E402
from official_tarag.schemas import KnowledgeDoc                         # noqa: E402

CACHE = RES_V2 / "official_parse_cache_v2.json"
M3_DIR = ROOT / "models" / "bge-m3"


def ensure_bge_m3():
    if (M3_DIR / "config.json").exists():
        return
    print("Downloading BAAI/bge-m3 (about 2.3 GB, once) into models/bge-m3 ...", flush=True)
    from huggingface_hub import snapshot_download
    snapshot_download("BAAI/bge-m3", local_dir=str(M3_DIR),
                      allow_patterns=["*.json", "pytorch_model.bin", "*.model", "1_Pooling/*"],
                      ignore_patterns=["onnx/*", "imgs/*"])


def parse_all(questions):
    cache = read_json(CACHE) if CACHE.exists() else {}
    todo = [q for q in dict.fromkeys(questions) if q not in cache]
    print(f"Stage-0 parse: {len(todo)} to do, {len(questions) - len(todo)} cached", flush=True)
    cl = groq_client()
    for n, q in enumerate(todo):
        try:
            out = groq_chat(cl, OFF.PARSER_MODEL, [{"role": "system", "content": OFF.PARSER_SYSTEM},
                                                  {"role": "user", "content": f"问题：{q}"}],
                            temperature=0.1, max_tokens=800, reasoning="low")
        except DailyLimit:
            print("Groq daily limit reached. Progress saved; run again later.")
            sys.exit(2)
        if not out.strip():
            print("  empty reply, will ask again next run"); continue
        p = OFF.parse_json(out)
        cache[q] = {"disease": str(p.get("disease", "")).strip(), "time": str(p.get("time", "")).strip(), "raw": out}
        write_json(CACHE, cache)
        if n % 20 == 0:
            print(f"  parsed {n + 1}/{len(todo)}", flush=True)
    missing = [q for q in questions if q not in cache]
    if missing:
        sys.exit(f"{len(missing)} questions not parsed yet; run again.")
    return cache


def run(ret, qs, parsed):
    out = []
    for q in qs:
        p = parsed[q["query"]]
        hits = ret.retrieve(p["disease"], p["time"], bm25_top_k=100, final_top_k=10)
        out.append({"id": q.get("id"), "query": q["query"], "parsed": {"disease": p["disease"], "time": p["time"]},
                    "retrieved": [h.doc.source for h in hits], "bm25": [round(h.bm25_score, 3) for h in hits],
                    "stage_score": [round(h.stage_score, 4) for h in hits]})
    r1 = sum(o["retrieved"][:1] == [q["gold"][0]] for o, q in zip(out, qs)) / len(qs)
    r10 = sum(q["gold"][0] in o["retrieved"] for o, q in zip(out, qs)) / len(qs)
    return out, r1, r10


def retriever(docs_parquet):
    docs_df = pd.read_parquet(docs_parquet)
    docs = [KnowledgeDoc(disease=r.disease, stage=r.time, treatment=r.answer, source=r.doc) for r in docs_df.itertuples()]
    t0 = time.time()
    ret = TimeAwareRetriever(docs, M3_DIR)
    print(f"stage embeddings ready in {time.time() - t0:.0f}s", flush=True)
    return ret


def main():
    qs = read_json(DATA_V2 / "lab_big_160_v2.json")
    parsed = parse_all([q["query"] for q in qs])
    ensure_bge_m3()
    out, r1, r10 = run(retriever(C.PROCESSED / "documents.parquet"), qs, parsed)
    write_json(RES_V2 / "official_retrieval_lab_big_160_v2.json", out)
    print(f"official TARAG v2 on 160: R@1 {r1:.3f}  R@10 {r10:.3f}")


if __name__ == "__main__":
    main()
