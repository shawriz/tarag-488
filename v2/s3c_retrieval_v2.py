"""v2 step 3c (PC): retrieval on the v2 data (v2 records, v2 questions).

Sets   : v2 test 2000 (data/v2/test_2000_v2.json) and the v2 lab 160 (data/v2/lab_big_160_v2.json; lab id T0004 =
         test_2000 item 4, so the 160 are taken from the same runs) plus the official TARAG retriever on the 160
         (results_v2/official_retrieval_lab_big_160_v2.json, top-10 only).
Methods: vector, BM25, hybrid RRF, time_aware with MiniLM and BGE-small (same code pipeline/retriever.py, HNSW, the
         v1 time_aware weights from results/time_aware_weights.json, not re-tuned).
Metrics: P@1, R@1, R@5, R@10, R@20, MRR (top 20), nDCG@20, record level. Gaps vs Naive RAG (vector, MiniLM):
         paired bootstrap 95% CI, 2,000 resamples.
v1 reference column: read from existing files only (no re-run): results/retrieval_test2000.json for test 2000;
         for the 160, R@1 / R@10 / MRR@10 from the stored v1 lab top-10 lists (lab/lab_prompts_big.json; official =
         "lab lists, tie noise possible"); Chinese reference from lab/lab_prompts_zh.json and
         results/official_retrieval_lab_big_160_zh.json.
All items AND passed-only (question and its gold record(s) passed the automatic translation checks,
"v2_passed_only" in data/v2/*_v2.json); failed items are never dropped from the "all items" numbers.
Output: results_v2/retrieval_v2.json, results_v2/retrieval_v2.md, results_v2/retrieval_v2_per_query.csv
Run:  python v2/s3c_retrieval_v2.py
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v2 import (DATA_V2, METRIC_KEYS, RES_V2, ROOT, mean_metrics, paired_ci, per_query_metrics, read_json,
                       use_v2_paths, write_json)

C = use_v2_paths()
from pipeline.models import embed_queries          # noqa: E402
from pipeline import retriever as RT               # noqa: E402
RT.TA_WEIGHTS_FILE = ROOT / "results" / "time_aware_weights.json"     # v1 weights, not re-tuned

METHODS = [("vector", "minilm"), ("bm25", "minilm"), ("hybrid", "minilm"), ("time_aware", "minilm"),
           ("vector", "bge"), ("hybrid", "bge"), ("time_aware", "bge")]
NAIVE = "vector (minilm)"
GAP_KEYS = ["R@1", "R@10", "MRR"]
# names in results/retrieval_test2000.json are the same method names
V1_TEST_FILE = ROOT / "results" / "retrieval_test2000.json"


def run(qs):
    lists = {}
    for model in ("minilm", "bge"):
        r = RT.Retriever(model)
        qv = embed_queries(model, [q["query"] for q in qs])
        for method, m in METHODS:
            if m != model:
                continue
            name = "bm25" if method == "bm25" else f"{method} ({model})"
            lists[name] = [[h["source_doc"] for h in r.search(q["query"], k=20, method=method, index="hnsw",
                                                               qv=qv[i:i + 1])[0]] for i, q in enumerate(qs)]
            print(f"  {name} done", flush=True)
    return lists


def summarise(lists, rel, top10_only=()):
    per = {n: [per_query_metrics(x, g) for x, g in zip(L, rel)] for n, L in lists.items()}
    res = {}
    for n, rows in per.items():
        m = mean_metrics(rows)
        if n in top10_only:
            m["R@20"] = m["nDCG@20"] = None            # official TARAG returns only 10 records
        res[n] = {"v2": m}
        if n != NAIVE and NAIVE in per:
            res[n]["gap_vs_naive"] = {k: paired_ci([y[k] for y in rows], [x[k] for x in per[NAIVE]]) for k in GAP_KEYS}
    return res


def v1_lists_metrics(lists, rel):
    m = mean_metrics([per_query_metrics(x, g) for x, g in zip(lists, rel)])
    return {"R@1": m["R@1"], "R@10": m["R@10"], "MRR@10": m["MRR"]}


def md_table(title, res, n, v1col):
    out = [f"## {title} ({n} questions)", "",
           "| Method | " + " | ".join(METRIC_KEYS) + " | R@1 vs Naive [95% CI] | v1 reference R@1 / R@10 |",
           "|---|" + "---|" * (len(METRIC_KEYS) + 2)]
    for name, row in res.items():
        m = row["v2"]
        vals = " | ".join("-" if m.get(k) is None else f"{m[k]:.3f}" for k in METRIC_KEYS)
        g = row.get("gap_vs_naive", {}).get("R@1")
        gap = f"{g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]" if g else "(baseline)"
        v1 = v1col.get(name)
        v1s = f"{v1['R@1']:.3f} / {v1['R@10']:.3f}{v1.get('note', '')}" if v1 else "-"
        out.append(f"| {name} | {vals} | {gap} | {v1s} |")
    return out + [""]


def main():
    t2 = read_json(DATA_V2 / "test_2000_v2.json")
    rel = [q["gold"] for q in t2]
    lists = run(t2)
    result = {"settings": {"k": 20, "index": "hnsw", "time_aware_weights": read_json(RT.TA_WEIGHTS_FILE),
                           "bootstrap": "paired, 2000 resamples, seed 0", "gaps": f"vs {NAIVE} (Naive RAG)"}}
    result["test2000"] = summarise(lists, rel)
    v1t = {}
    if V1_TEST_FILE.exists():
        old = read_json(V1_TEST_FILE)
        for n in result["test2000"]:
            if n in old:
                v1t[n] = {"R@1": old[n]["R@1"], "R@10": old[n]["R@10"], "MRR@10": old[n]["MRR"]}
    result["v1_reference_test2000"] = v1t

    lab = read_json(DATA_V2 / "lab_big_160_v2.json")
    idx = [int(q["id"][1:]) for q in lab]
    assert all(t2[i]["gold"] == q["gold"] for i, q in zip(idx, lab))
    lrel = [q["gold"] for q in lab]
    sub = {n: [L[i] for i in idx] for n, L in lists.items()}
    off = RES_V2 / "official_retrieval_lab_big_160_v2.json"
    if off.exists():
        o = {x["id"]: x["retrieved"] for x in read_json(off)}
        sub["official TARAG"] = [o[q["id"]] for q in lab]
    result["lab160"] = summarise(sub, lrel, top10_only=("official TARAG",))
    # passed-only subsets (no re-run: same ranked lists, fewer questions)
    keep = [i for i, q in enumerate(t2) if q.get("v2_passed_only", True)]
    result["test2000_passed_only"] = summarise({n: [L[i] for i in keep] for n, L in lists.items()}, [rel[i] for i in keep])
    lkeep = [j for j, q in enumerate(lab) if q.get("v2_passed_only", True)]
    result["lab160_passed_only"] = summarise({n: [L[j] for j in lkeep] for n, L in sub.items()}, [lrel[j] for j in lkeep],
                                             top10_only=("official TARAG",))
    result["passed_only_counts"] = {"test2000": len(keep), "lab160": len(lkeep)}
    # v1 reference on the 160 from the stored lab prompt lists (no re-run)
    v1l = {}
    pb = ROOT / "lab" / "lab_prompts_big.json"
    if pb.exists():
        stored = {(p["method"], p["id"]): p["retrieved"] for p in read_json(pb)}
        for name, me, note in ((NAIVE, "naive_rag", ""), ("time_aware (minilm)", "time_aware", ""),
                               ("official TARAG", "tarag_official", " (lab lists, tie noise possible)")):
            if all((me, q["id"]) in stored for q in lab):
                v1l[name] = {**v1_lists_metrics([stored[(me, q["id"])] for q in lab], lrel), "note": note}
    zh = {}
    pz = ROOT / "lab" / "lab_prompts_zh.json"
    if pz.exists():
        d = {p["id"]: p["retrieved"] for p in read_json(pz) if p["method"] == "zh_naive"}
        zh["Chinese dense (BGE-M3)"] = v1_lists_metrics([d[q["id"]] for q in lab], lrel)
    oz = ROOT / "results" / "official_retrieval_lab_big_160_zh.json"
    if oz.exists():
        d = {x["id"]: x["retrieved"] for x in read_json(oz)}
        zh["Chinese official TARAG (lab lists, tie noise possible)"] = v1_lists_metrics([d[q["id"]] for q in lab], lrel)
    result["v1_reference_lab160"] = v1l
    result["chinese_reference_lab160"] = zh
    write_json(RES_V2 / "retrieval_v2.json", result)

    md = ["# Retrieval on v2 (new consistent English translation)", "",
          "Same code and settings as v1, nothing re-tuned. R@1 vs Naive = paired bootstrap 95% CI against vector (MiniLM).",
          "v1 reference = old numbers read from existing result files (no re-run). MRR here is on the top 20 "
          "(the v1 file used the top 10).", ""]
    md += md_table("v2 TAQA test 2000", result["test2000"], len(t2), v1t)
    md += md_table("v2 lab 160 questions", result["lab160"], len(lab), v1l)
    md += ["Passed-only = the question and its gold record passed the automatic translation checks.", ""]
    md += md_table("v2 TAQA test 2000, passed-only", result["test2000_passed_only"],
                   result["passed_only_counts"]["test2000"], {})
    md += md_table("v2 lab 160 questions, passed-only", result["lab160_passed_only"],
                   result["passed_only_counts"]["lab160"], {})
    if zh:
        md += ["Chinese reference on the same 160 (old runs, top-10 lists):", "", "| Method | R@1 | R@10 | MRR@10 |",
               "|---|---|---|---|"] + [f"| {n} | {m['R@1']:.3f} | {m['R@10']:.3f} | {m['MRR@10']:.3f} |" for n, m in zh.items()]
    (RES_V2 / "retrieval_v2.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    names = list(lists)
    with open(RES_V2 / "retrieval_v2_per_query.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["test_idx", "gold", "query_v2", "query_zh"] + [f"rank {n}" for n in names])
        for i, q in enumerate(t2):
            w.writerow([i, " ".join(q["gold"]), q["query"], q.get("query_zh", "")] +
                       [next((j + 1 for j, d in enumerate(lists[n][i]) if d in q["gold"]), "miss") for n in names])
    print("\n".join(md))


if __name__ == "__main__":
    main()
