"""Shared helpers for the "v2 English" experiment (new consistent translation of TAQA from Chinese).

Nothing here writes into the v1 folders. All v2 files go to:
  data/v2/        glossary, Chinese questions, v2 records and v2 question sets
  artifacts_v2/   v2 embeddings and FAISS indexes
  results_v2/     every v2 result
"""
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_TEST = os.environ.get("TARAG_V2_TEST_DIR")          # only for the code test: everything goes to a scratch folder
DATA_V2 = Path(_TEST) / "data_v2" if _TEST else ROOT / "data" / "v2"
PROC_V2 = DATA_V2 / "processed"
ART_V2 = Path(_TEST) / "artifacts_v2" if _TEST else ROOT / "artifacts_v2"
RES_V2 = Path(_TEST) / "results_v2" if _TEST else ROOT / "results_v2"
KAGGLE_V2 = ROOT / "kaggle_v2"
for _d in (DATA_V2, RES_V2, KAGGLE_V2):
    _d.mkdir(parents=True, exist_ok=True)

GLOSSARY = DATA_V2 / "pest_glossary.json"
QUESTIONS_ZH = DATA_V2 / "questions_zh.json"          # what Kaggle translates (Chinese text only)
QUESTION_MAP = DATA_V2 / "question_map.json"          # PC only: set -> item -> source key
DOCS_EN_V2 = DATA_V2 / "docs.en_v2.json"
SETS = {"test_2000": "test_2000.json", "dev_600": "dev_600.json",
        "lab_big_160": "lab_big_160.json", "hand30": "test_queries_30.json"}

CJK = re.compile(r"[㐀-䶿一-鿿]")


def read_json(path):
    """Reads JSON or JSONL; utf-8-sig so files written by PowerShell (with BOM) also work."""
    text = Path(path).read_text(encoding="utf-8-sig")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(l.lstrip("﻿")) for l in text.splitlines() if l.strip()]


def read_jsonl(path):
    out = []
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
            line = line.strip().lstrip("﻿")
            if line:
                out.append(json.loads(line))
    return out


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def use_v2_paths():
    """Points config.py at the v2 folders (in memory only; config.py itself is not changed).
    Must be called BEFORE importing pipeline.retriever (it reads C.RESULTS at import time)."""
    import config as C
    C.DOCS_FILE = DOCS_EN_V2
    C.PROCESSED = PROC_V2
    C.ARTIFACTS = ART_V2
    C.RESULTS = RES_V2
    return C


# ---------------- Groq (OpenAI-compatible) with rate-limit handling ----------------
class DailyLimit(Exception):
    pass


def groq_client():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    key = os.getenv("GROQ_API_KEY", "")
    if not key:
        raise SystemExit("No GROQ_API_KEY in .env. Put your key in .env first (see README.md step 3).")
    from openai import OpenAI
    return OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1", max_retries=0, timeout=180)


def groq_chat(cl, model, messages, temperature=0.0, max_tokens=4000, reasoning="low", tries=6):
    """One chat call. Waits on per-minute limits; raises DailyLimit on per-day limits
    (the caller saves progress and stops cleanly). The key is never printed."""
    for attempt in range(tries):
        try:
            r = cl.chat.completions.create(model=model, temperature=temperature, max_tokens=max_tokens,
                                           messages=messages, reasoning_effort=reasoning)
            return r.choices[0].message.content or ""
        except Exception as e:
            low = str(e).lower()
            if "per day" in low or "(tpd)" in low or "(rpd)" in low or "limit: 0" in low:
                raise DailyLimit(model)
            if "error code: 401" in low or "invalid api key" in low:
                raise SystemExit("Groq says the API key is not valid. Check GROQ_API_KEY in .env.")
            m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", low)
            wait = (int(m.group(1) or 0) * 60 + float(m.group(2)) + 1) if m else 15 * (attempt + 1)
            print(f"  {model}: waiting {wait:.0f}s ({low[:60]})", flush=True)
            time.sleep(min(wait, 300))
    return ""


def json_from(text, kind="list"):
    body = re.split(r"</think>", text or "")[-1]
    pat = r"\[\s*\{.*\}\s*\]" if kind == "list" else r"\{.*\}"
    m = re.search(pat, body, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


# ---------------- glossary matching (longest match first) ----------------
def glossary_matches(text_zh, glossary):
    """Chinese pest/disease names from the glossary that occur in the text, longest first,
    without overlaps. Returns list of (zh, en)."""
    names = sorted((k for k in glossary if len(k) >= 2), key=len, reverse=True)
    taken = [False] * len(text_zh)
    found = []
    for n in names:
        start = text_zh.find(n)
        while start != -1:
            if not any(taken[start:start + len(n)]):
                for i in range(start, start + len(n)):
                    taken[i] = True
                if n not in [f[0] for f in found]:
                    found.append((n, glossary[n]["en"]))
            start = text_zh.find(n, start + 1)
    return found


# ---------------- retrieval metrics (per query, for paired bootstrap) ----------------
def per_query_metrics(ranked, relevant):
    """ranked: list of record ids (top 20); relevant: list of gold ids."""
    import math
    rel = set(relevant)
    hit = [d in rel for d in ranked]
    out = {"P@1": float(hit[0]) if hit else 0.0}
    for k in (1, 5, 10, 20):
        out[f"R@{k}"] = sum(hit[:k]) / len(rel)
    out["MRR"] = next((1 / (i + 1) for i, h in enumerate(hit) if h), 0.0)
    dcg = sum(1 / math.log2(i + 2) for i, h in enumerate(hit[:20]) if h)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(rel), 20)))
    out["nDCG@20"] = dcg / idcg
    return out


METRIC_KEYS = ["P@1", "R@1", "R@5", "R@10", "R@20", "MRR", "nDCG@20"]


def mean_metrics(rows):
    return {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in METRIC_KEYS if rows and k in rows[0]}


def paired_ci(a, b, n=2000, seed=0):
    """mean(a - b) and its paired bootstrap 95% interval (2,000 resamples)."""
    import numpy as np
    d = np.asarray(a, float) - np.asarray(b, float)
    if not len(d):
        return None
    rng = np.random.default_rng(seed)
    ms = np.sort(d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1))
    return [round(float(d.mean()), 4), round(float(ms[int(0.025 * n)]), 4), round(float(ms[int(0.975 * n)]), 4)]
