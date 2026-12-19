"""Runs the OFFICIAL TARAG retrieval (github.com/lee-hash1/agri_rag) on our questions.

Stage 0  parser LLM -> {"disease","time"}   (official prompt, unchanged; LLM = Groq openai/gpt-oss-20b,
                                              because the paper and the code do not fix one)
Stage 1  BM25 on the record's disease field, top 100          (official TimeAwareRetriever, unchanged)
Stage 2  cosine(query time, record stage) re-rank, top 10      (embedding model = BAAI/bge-m3, the
                                                                example named in the official README)
Run:  python official_tarag/run_official_retrieval.py eval/lab_big_160.json            (English)
      python official_tarag/run_official_retrieval.py eval/lab_big_160_zh.json zh      (Chinese original:
            questions = "query_zh", records = TAQA docs.zh.json, the paper's own language)
Output: results/official_retrieval_<set>.json  (parsed disease/time + top-10 record ids and scores)
"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C
import pandas as pd

from official_tarag.retriever import TimeAwareRetriever
from official_tarag.schemas import KnowledgeDoc

# Official Stage-0 prompt (tarag/pipeline.py, QueryParser), unchanged
PARSER_SYSTEM = ("你是问题解析器。请从用户农业问题中提取病虫害名称和时间信息。"
                 "只输出 JSON 对象，格式为："
                 '{"disease":"", "time":""}。'
                 "如果某项缺失，返回空字符串。")
PARSER_MODEL = "openai/gpt-oss-20b"
CACHE = C.RESULTS / "official_parse_cache.json"          # one cache for both languages (key = question text)
ZH_DOCS = C.RAW / "docs.zh.json"


def parse_json(text):
    text = (text or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*?\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return {"disease": "", "time": ""}          # official fallback


def parse_queries(questions):
    from openai import OpenAI
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    cl = OpenAI(api_key=C.LLM_API_KEY, base_url=C.LLM_BASE_URL)
    for n, q in enumerate(questions):
        if q in cache:
            continue
        for attempt in range(5):
            try:
                r = cl.chat.completions.create(
                    model=PARSER_MODEL, temperature=0.1, max_tokens=800, reasoning_effort="low",
                    messages=[{"role": "system", "content": PARSER_SYSTEM},
                              {"role": "user", "content": f"问题：{q}"}])
                out = r.choices[0].message.content or ""
                if out.strip():
                    break
            except Exception as e:                      # rate limit: wait and retry
                print("  retry:", str(e)[:120]); time.sleep(10 * (attempt + 1))
        p = parse_json(out)
        cache[q] = {"disease": str(p.get("disease", "")).strip(), "time": str(p.get("time", "")).strip(),
                    "raw": out}
        CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
        if n % 20 == 0:
            print(f"  parsed {n + 1}/{len(questions)}")
    return cache


def main(set_file, lang, embed_dir):
    qs = json.loads((ROOT / set_file).read_text(encoding="utf-8"))
    field = "query_zh" if lang == "zh" else "query"
    docs_df = pd.read_parquet(C.PROCESSED / "documents.parquet")       # same 6,029 record ids in both languages
    if lang == "zh":
        zh = {d["doc"]: d for d in json.loads(ZH_DOCS.read_text(encoding="utf-8"))}
        docs = [KnowledgeDoc(disease=zh[r.doc]["disease"], stage=zh[r.doc]["time"], treatment=zh[r.doc]["answer"],
                             source=r.doc) for r in docs_df.itertuples()]
    else:
        docs = [KnowledgeDoc(disease=r.disease, stage=r.time, treatment=r.answer, source=r.doc)
                for r in docs_df.itertuples()]
    parsed = parse_queries([q[field] for q in qs])
    t0 = time.time()
    ret = TimeAwareRetriever(docs, embed_dir)          # encodes all 6,029 stage texts
    print(f"stage embeddings ready in {time.time() - t0:.0f}s")
    out = []
    for q in qs:
        p = parsed[q[field]]
        hits = ret.retrieve(p["disease"], p["time"], bm25_top_k=100, final_top_k=10)
        out.append({"id": q.get("id"), "query": q[field], "parsed": {"disease": p["disease"], "time": p["time"]},
                    "retrieved": [h.doc.source for h in hits],
                    "bm25": [round(h.bm25_score, 3) for h in hits],
                    "stage_score": [round(h.stage_score, 4) for h in hits]})
    f = C.RESULTS / f"official_retrieval_{Path(set_file).stem}.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "en",
         sys.argv[3] if len(sys.argv) > 3 else str(ROOT / "models" / "bge-m3"))
