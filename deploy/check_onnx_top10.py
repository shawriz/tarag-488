"""Checks that the online engine (ONNX query embeddings) gives the same top-10 as our current retriever.

Step 1, on the PC with the project venv (uses sentence-transformers, the way all results were made):
    .venv\\Scripts\\python.exe deploy\\check_onnx_top10.py --make-reference
    -> deploy/check/reference_50.json: first 50 questions of data/v2/test_2000_v2.json, their
       sentence-transformers query vectors and the top-10 records of vector / hybrid / time_aware / bm25.
Step 2, in the deploy environment (no PyTorch):
    python deploy/check_onnx_top10.py
    -> compares (a) the engine with the SAME query vectors (checks the copied search code) and
       (b) the engine with fastembed ONNX query vectors (checks the embeddings), writes deploy/check/onnx_check.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REF = HERE / "check" / "reference_50.json"
METHODS = ["vector", "hybrid", "time_aware", "bm25"]
N = 50


def make_reference():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "v2"))
    from common_v2 import use_v2_paths, read_json
    use_v2_paths()
    from pipeline.models import embed_queries
    from pipeline import retriever as RT
    RT.TA_WEIGHTS_FILE = ROOT / "results" / "time_aware_weights.json"     # what the v2 runs used
    qs = read_json(ROOT / "data" / "v2" / "test_2000_v2.json")[:N]
    r = RT.Retriever("minilm")
    qv = embed_queries("minilm", [q["query"] for q in qs])
    out = {"questions": [q["query"] for q in qs], "gold": [q["gold"] for q in qs], "qv": qv.tolist(), "top10": {}}
    for m in METHODS:
        out["top10"][m] = [[h["source_doc"] for h in r.search(q["query"], k=10, method=m, index="hnsw",
                                                               qv=qv[i:i + 1])[0]] for i, q in enumerate(qs)]
    REF.parent.mkdir(exist_ok=True)
    REF.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("reference written:", REF)


def compare():
    sys.path.insert(0, str(HERE))
    from engine import get_engine, embed_query
    ref = json.loads(REF.read_text(encoding="utf-8"))
    eng = get_engine()
    qv_st = np.asarray(ref["qv"], dtype=np.float32)
    qv_onnx = np.vstack([embed_query(q) for q in ref["questions"]])
    cos = (qv_st * qv_onnx).sum(1)
    report = {"questions": len(ref["questions"]),
              "cosine_st_vs_onnx": {"min": round(float(cos.min()), 6), "mean": round(float(cos.mean()), 6)}}
    ok = True
    for m in METHODS:
        row = {}
        for tag, qv in (("same_vectors", qv_st), ("onnx_vectors", qv_onnx)):
            lists = [[h["source_doc"] for h in eng.search(q, k=10, method=m, qv=qv[i:i + 1])[0]]
                     for i, q in enumerate(ref["questions"])]
            same_list = sum(a == b for a, b in zip(lists, ref["top10"][m]))
            same_set = sum(set(a) == set(b) for a, b in zip(lists, ref["top10"][m]))
            same_top1 = sum(a[:1] == b[:1] for a, b in zip(lists, ref["top10"][m]))
            r1 = np.mean([bool(set(a[:1]) & set(g)) for a, g in zip(lists, ref["gold"])])
            r10 = np.mean([bool(set(a[:10]) & set(g)) for a, g in zip(lists, ref["gold"])])
            row[tag] = {"identical_top10_order": f"{same_list}/{N}", "same_top10_set": f"{same_set}/{N}",
                        "same_top1": f"{same_top1}/{N}", "R@1": round(float(r1), 3), "R@10": round(float(r10), 3)}
            if same_set < N:
                ok = False
        ref_r1 = np.mean([bool(set(a[:1]) & set(g)) for a, g in zip(ref["top10"][m], ref["gold"])])
        ref_r10 = np.mean([bool(set(a[:10]) & set(g)) for a, g in zip(ref["top10"][m], ref["gold"])])
        row["reference"] = {"R@1": round(float(ref_r1), 3), "R@10": round(float(ref_r10), 3)}
        report[m] = row
    report["all_top10_sets_identical"] = ok
    (HERE / "check" / "onnx_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    make_reference() if "--make-reference" in sys.argv else compare()
