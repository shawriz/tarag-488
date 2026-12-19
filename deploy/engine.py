"""Search engine for the online demo: the same math as pipeline/retriever.py, without PyTorch.

- Query embeddings: fastembed (ONNX) all-MiniLM-L6-v2. The record embeddings are the ones made for the
  v2 experiment (artifacts_v2), so only the question is embedded here.
- FAISS HNSW (M=32, efSearch=64), BM25 on the chunk text, BM25 on the pest-name field,
  time-aware re-ranking with the weights in data/time_aware_weights.json.
- Methods: vector, bm25, hybrid (RRF), time_aware. Cross-encoder re-ranking is off (too big for 512 MB).
"""
import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

DATA = Path(__file__).resolve().parent / "data"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_CACHE = os.getenv("FASTEMBED_CACHE", str(Path(__file__).resolve().parent / "model_cache"))
HNSW_EF_SEARCH = 64
POOL = 200

# ---- copied unchanged from pipeline/retriever.py ----
STOP = set("""a an the of in on at to for and or is are be was were it its this that these those
how what which when where who should do does did can could will would i my we our you your
there their any if as by with from about into during before after than then so not no
prevent prevented prevention control controlled managed manage management likely prone get
easy easily occur occurs happen spray sprayed pesticide pesticides need needs advance routine
done period stage time high incidence""".split())

TIME_WORDS = {
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "spring", "summer", "autumn", "fall", "winter",
    "early", "mid", "late", "flowering", "bloom", "blossom", "bud", "budding", "sprouting",
    "seedling", "seedlings", "transplanting", "planting", "sowing", "harvest", "harvesting",
    "fruit", "fruiting", "young", "mature", "ripening", "germination", "tillering", "heading",
    "jointing", "booting", "overwintering", "overwinter", "dormant", "dormancy", "emergence",
    "hatching", "larvae", "larval", "adult", "adults", "egg", "eggs", "nymph", "nymphs",
    "rainy", "rain", "drought", "storage", "postharvest", "post", "leaf", "shoot", "germ"}


def tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", str(text).lower()) if w not in STOP]


def time_terms(text):
    return {w for w in re.findall(r"[a-z]+", str(text).lower()) if w in TIME_WORDS}


@lru_cache(maxsize=1)
def embedder():
    from fastembed import TextEmbedding
    return TextEmbedding(MODEL_NAME, cache_dir=MODEL_CACHE, threads=1)


def embed_query(text):
    v = np.asarray(next(iter(embedder().embed([text]))), dtype=np.float32)
    v /= np.linalg.norm(v) + 1e-12          # same as normalize_embeddings=True
    return v[None, :]


class Engine:
    def __init__(self):
        rows = json.loads((DATA / "chunks.json").read_text(encoding="utf-8"))
        self.chunk_id, self.source_doc, self.disease, self.time, self.text = (list(c) for c in zip(*rows))
        self.doc_of = np.array(self.source_doc)
        self.emb = np.load(DATA / "emb_minilm.npy")
        self.f_time = np.load(DATA / "field_minilm_time.npy")
        self.index = faiss.read_index(str(DATA / "index_minilm_hnsw.faiss"))
        self.index.hnsw.efSearch = HNSW_EF_SEARCH
        self.bm25 = BM25Okapi([tokens(t) for t in self.text])
        self.name_bm25 = BM25Okapi([tokens(t) or ["_"] for t in self.disease])
        self.time_sets = [time_terms(t) for t in self.time]
        self.w = json.loads((DATA / "time_aware_weights.json").read_text(encoding="utf-8"))["minilm"]
        self.disease_l = [d.lower() for d in self.disease]
        self.time_l = [t.lower() for t in self.time]

    def _allowed(self, filters):
        if not filters:
            return None
        m = np.ones(len(self.text), bool)
        if filters.get("disease"):
            f = filters["disease"].lower()
            m &= np.array([f in d for d in self.disease_l])
        if filters.get("time"):
            f = filters["time"].lower()
            m &= np.array([f in t for t in self.time_l])
        return np.where(m)[0]

    def _collapse(self, idx_list, scores, k):
        out, seen = [], set()
        for i, s in zip(idx_list, scores):
            if i < 0:
                continue
            d = self.doc_of[i]
            if d in seen:
                continue
            seen.add(d)
            out.append((int(i), float(s)))
            if len(out) == k:
                break
        return out

    def _dense(self, qv, n, allowed):
        if allowed is not None:
            s = self.emb[allowed] @ qv[0]
            o = np.argsort(-s)[:n]
            return allowed[o], s[o]
        D, I = self.index.search(qv, n)
        return I[0], D[0]

    def _bm25_rank(self, q, n, allowed):
        s = self.bm25.get_scores(tokens(q))
        if allowed is not None:
            mask = np.full(len(s), -1e9)
            mask[allowed] = s[allowed]
            s = mask
        o = np.argsort(-s)[:n]
        return o, s[o]

    @staticmethod
    def _rrf(rankings, k=60):
        score = {}
        for r in rankings:
            for pos, i in enumerate(r):
                score[i] = score.get(i, 0) + 1.0 / (k + pos + 1)
        items = sorted(score.items(), key=lambda x: -x[1])
        return np.array([i for i, _ in items]), np.array([s for _, s in items])

    def _time_aware(self, query, qv, pool, allowed):
        dI, _ = self._dense(qv, pool, allowed)
        ns = self.name_bm25.get_scores(tokens(query))
        if allowed is not None:
            tmp = np.zeros_like(ns); tmp[allowed] = ns[allowed]; ns = tmp
        nI = np.argsort(-ns)[:pool]
        cand = np.unique(np.concatenate([dI[dI >= 0], nI]))
        dense = self.emb[cand] @ qv[0]
        name = ns[cand] / (ns.max() + 1e-9)
        tvec = self.f_time[cand] @ qv[0]
        qt = time_terms(query)
        tkw = np.array([len(qt & self.time_sets[i]) / (len(qt) or 1) for i in cand])

        def mm(x):
            return (x - x.min()) / (x.max() - x.min() + 1e-9)
        w = self.w
        s = w["dense"] * mm(dense) + w["name"] * name + w["time"] * mm(tvec) + w["time_kw"] * tkw
        o = np.argsort(-s)
        return cand[o], s[o]

    def search(self, query, k=5, method="time_aware", filters=None, qv=None, pool=POOL):
        t0 = time.perf_counter()
        allowed = self._allowed(filters)
        if allowed is not None and len(allowed) == 0:
            return [], 0.0
        if qv is None and method != "bm25":
            qv = embed_query(query)
        if method == "vector":
            I, S = self._dense(qv, pool, allowed)
        elif method == "bm25":
            I, S = self._bm25_rank(query, pool, allowed)
        elif method == "hybrid":
            I, S = self._rrf([self._dense(qv, pool, allowed)[0], self._bm25_rank(query, pool, allowed)[0]])
        elif method == "time_aware":
            I, S = self._time_aware(query, qv, pool, allowed)
        else:
            raise ValueError(method)
        hits = self._collapse(I, S, k)
        ms = (time.perf_counter() - t0) * 1000
        return [self._record(i, s, r + 1) for r, (i, s) in enumerate(hits)], ms

    def _record(self, i, score, rank):
        return {"rank": rank, "chunk_id": self.chunk_id[i], "source_doc": self.source_doc[i],
                "disease": self.disease[i], "time": self.time[i], "score": round(score, 4), "text": self.text[i]}


@lru_cache(maxsize=1)
def get_engine():
    return Engine()
