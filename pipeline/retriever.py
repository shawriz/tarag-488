"""Retrieval engine shared by the FastAPI backend and the evaluation scripts.

Methods
  vector     : FAISS dense search (index type chosen by the user)
  bm25       : keyword search (BM25 over the chunk text)
  hybrid     : vector + BM25 joined with Reciprocal Rank Fusion (RRF)  [bonus]
  time_aware : our light version of TARAG: pest-name match (BM25 on the name field + dense)
               then re-rank by how close the record's time is to the time in the question
Options
  filters    : metadata filter on pest/disease name and time text      [bonus]
  rerank     : cross-encoder re-ranker on the top results              [bonus]
All methods return SOURCE RECORDS (chunks of the same record are merged, best score kept).
"""
import json
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from pipeline.models import embed_queries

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

MODEL_NOTE = {"minilm": "all-MiniLM-L6-v2", "bge": "bge-small-en-v1.5"}
# Weights for time_aware, tuned on the 600-question DEV set (eval/tune_time_aware.py)
TA_WEIGHTS_FILE = C.RESULTS / "time_aware_weights.json"
DEFAULT_TA = {"dense": 0.35, "name": 0.35, "time": 0.2, "time_kw": 0.1}


def tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", str(text).lower()) if w not in STOP]


def time_terms(text):
    return {w for w in re.findall(r"[a-z]+", str(text).lower()) if w in TIME_WORDS}


def build_index(kind, emb):
    d = emb.shape[1]
    if kind == "flat":
        idx = faiss.IndexFlatIP(d)
    elif kind == "ivf":
        idx = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, C.IVF_NLIST, faiss.METRIC_INNER_PRODUCT)
    elif kind == "pq":
        idx = faiss.IndexPQ(d, C.PQ_M, C.PQ_BITS, faiss.METRIC_INNER_PRODUCT)
    elif kind == "ivfpq":
        idx = faiss.IndexIVFPQ(faiss.IndexFlatIP(d), d, C.IVF_NLIST, C.PQ_M, C.PQ_BITS,
                               faiss.METRIC_INNER_PRODUCT)
    elif kind == "hnsw":
        idx = faiss.IndexHNSWFlat(d, C.HNSW_M, faiss.METRIC_INNER_PRODUCT)
        idx.hnsw.efConstruction = C.HNSW_EF_CONSTRUCTION
    else:
        raise ValueError(kind)
    if not idx.is_trained:
        idx.train(emb)
    idx.add(emb)
    set_search_params(idx, kind)
    return idx


def set_search_params(idx, kind, nprobe=None, ef=None):
    if kind in ("ivf", "ivfpq"):
        idx.nprobe = nprobe or C.IVF_NPROBE
    if kind == "hnsw":
        idx.hnsw.efSearch = ef or C.HNSW_EF_SEARCH


class Retriever:
    def __init__(self, model="minilm", chunk=C.FINAL_CHUNK):
        self.model, self.chunk = model, chunk
        self.chunks = pd.read_parquet(C.PROCESSED / f"chunks_{chunk}.parquet")
        self.emb = np.load(C.ARTIFACTS / f"emb_{model}_{chunk}.npy")
        self.doc_of = self.chunks.source_doc.to_numpy()
        self.indexes = {}
        self._bm25 = None
        self._name_bm25 = None
        self.dup_map = json.loads((C.PROCESSED / "duplicate_map.json").read_text())
        if chunk == C.FINAL_CHUNK:
            self.f_name = np.load(C.ARTIFACTS / f"field_{model}_disease.npy")
            self.f_time = np.load(C.ARTIFACTS / f"field_{model}_time.npy")
        w = json.loads(TA_WEIGHTS_FILE.read_text()) if TA_WEIGHTS_FILE.exists() else {}
        self.ta_w = w.get(model, DEFAULT_TA)

    # ---------- indexes ----------
    def index(self, kind):
        if kind not in self.indexes:
            path = C.ARTIFACTS / f"index_{self.model}_{self.chunk}_{kind}.faiss"
            if path.exists():
                idx = faiss.read_index(str(path))
                set_search_params(idx, kind)
            else:
                idx = build_index(kind, self.emb)
            self.indexes[kind] = idx
        return self.indexes[kind]

    @property
    def bm25(self):
        if self._bm25 is None:
            self._bm25 = BM25Okapi([tokens(t) for t in self.chunks.text])
        return self._bm25

    @property
    def name_bm25(self):
        if self._name_bm25 is None:
            self._name_bm25 = BM25Okapi([tokens(t) or ["_"] for t in self.chunks.disease])
        return self._name_bm25

    # ---------- helpers ----------
    def _allowed(self, filters):
        if not filters:
            return None
        m = np.ones(len(self.chunks), bool)
        if filters.get("disease"):
            m &= self.chunks.disease.str.contains(filters["disease"], case=False, regex=False).to_numpy()
        if filters.get("time"):
            m &= self.chunks.time.str.contains(filters["time"], case=False, regex=False).to_numpy()
        return np.where(m)[0]

    def _collapse(self, idx_list, scores, k):
        """chunk ranks -> unique source records (keep the best chunk of each record)"""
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

    def _dense(self, qv, kind, n, allowed):
        if allowed is not None:            # filtered: exact search inside the allowed subset
            s = self.emb[allowed] @ qv[0]
            o = np.argsort(-s)[:n]
            return allowed[o], s[o]
        D, I = self.index(kind).search(qv, n)
        return I[0], D[0]

    def _bm25_rank(self, q, n, allowed):
        s = self.bm25.get_scores(tokens(q))
        if allowed is not None:
            mask = np.full(len(s), -1e9)
            mask[allowed] = s[allowed]
            s = mask
        o = np.argsort(-s)[:n]
        return o, s[o]

    # ---------- main entry ----------
    def search(self, query, k=5, method="vector", index="hnsw", filters=None, rerank=False,
               qv=None, pool=200):
        t0 = time.perf_counter()
        allowed = self._allowed(filters)
        if allowed is not None and len(allowed) == 0:
            return [], 0.0
        if qv is None and method != "bm25":
            qv = embed_queries(self.model, [query])
        if method == "vector":
            I, S = self._dense(qv, index, pool, allowed)
        elif method == "bm25":
            I, S = self._bm25_rank(query, pool, allowed)
        elif method == "hybrid":
            I, S = self._rrf([self._dense(qv, index, pool, allowed)[0],
                              self._bm25_rank(query, pool, allowed)[0]])
        elif method == "time_aware":
            I, S = self._time_aware(query, qv, index, pool, allowed)
        else:
            raise ValueError(method)
        hits = self._collapse(I, S, max(k, 20) if rerank else k)
        if rerank:
            hits = self._cross_rerank(query, hits)[:k]
        ms = (time.perf_counter() - t0) * 1000
        return [self._record(i, s, r + 1) for r, (i, s) in enumerate(hits)], ms

    def _rrf(self, rankings, k=60, weights=None):
        score = {}
        for j, r in enumerate(rankings):
            w = 1.0 if weights is None else weights[j]
            for pos, i in enumerate(r):
                score[i] = score.get(i, 0) + w / (k + pos + 1)
        items = sorted(score.items(), key=lambda x: -x[1])
        return np.array([i for i, _ in items]), np.array([s for _, s in items])

    def time_aware_scores(self, query, qv, index="hnsw", pool=200, allowed=None):
        """Returns candidate chunk ids and the 4 feature columns (each scaled 0-1)."""
        dI, _ = self._dense(qv, index, pool, allowed)
        ns = self.name_bm25.get_scores(tokens(query))
        if allowed is not None:
            tmp = np.zeros_like(ns); tmp[allowed] = ns[allowed]; ns = tmp
        nI = np.argsort(-ns)[:pool]
        cand = np.unique(np.concatenate([dI[dI >= 0], nI]))
        dense = self.emb[cand] @ qv[0]
        name = ns[cand] / (ns.max() + 1e-9)
        tvec = self.f_time[cand] @ qv[0]
        qt = time_terms(query)
        tkw = np.array([len(qt & time_terms(t)) / (len(qt) or 1) for t in self.chunks.time.iloc[cand]])

        def mm(x):
            return (x - x.min()) / (x.max() - x.min() + 1e-9)
        return cand, np.vstack([mm(dense), name, mm(tvec), tkw])

    def _time_aware(self, query, qv, index, pool, allowed, w=None):
        w = w or self.ta_w
        cand, F = self.time_aware_scores(query, qv, index, pool, allowed)
        s = w["dense"] * F[0] + w["name"] * F[1] + w["time"] * F[2] + w["time_kw"] * F[3]
        o = np.argsort(-s)
        return cand[o], s[o]

    def _cross_rerank(self, query, hits):
        ce = get_cross_encoder()
        texts = [self.chunks.text.iloc[i] for i, _ in hits]
        sc = ce.predict([(query, t) for t in texts], show_progress_bar=False)
        o = np.argsort(-np.asarray(sc))
        return [(hits[j][0], float(sc[j])) for j in o]

    def _record(self, i, score, rank):
        c = self.chunks.iloc[i]
        return {"rank": rank, "chunk_id": c.chunk_id, "source_doc": c.source_doc,
                "disease": c.disease, "time": c.time, "score": round(score, 4), "text": c.text}


@lru_cache(maxsize=1)
def get_cross_encoder():
    from sentence_transformers import CrossEncoder
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")


@lru_cache(maxsize=4)
def get_retriever(model="minilm", chunk=C.FINAL_CHUNK):
    return Retriever(model, chunk)
