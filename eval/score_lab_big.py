"""Scores the big lab run (9 Dec): results/lab_generation_big.jsonl, made from lab/lab_prompts_big.json.

Paper-style F1@10 of pesticide + dosage (eval/f1_pesticide.py, v2 matcher), per model and method,
per time category, and a paired bootstrap 95% interval for "method minus Naive RAG"
(same questions, so the gap is measured fairly).

Run:  python eval/score_lab_big.py            (TAQA English, 160 questions)
      python eval/score_lab_big.py bangla     (BanglaTAQA, 124 questions: lab_prompts_bangla.json)
      python eval/score_lab_big.py zh         (same 160 questions in Chinese, Chinese records, Chinese matcher)
Output: results/generation_f1_big.json (or _bangla) and a per-question csv.
Bangla answers also get "bangla_share" = share of letters that are Bangla script.
"""
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C
import pandas as pd
from eval.f1_pesticide import prf
from pipeline.rag import NOT_FOUND, clean

RUNS = {"big": ("lab_prompts_big.json", "lab_generation_big.jsonl", "naive_rag",
                 ["direct", "naive_rag", "time_aware", "tarag_official"]),
        "bangla": ("lab_prompts_bangla.json", "lab_generation_bangla.jsonl", "en_ours",
                   ["en_ours", "bn_ours", "bn_bge_m3"]),
        "zh": ("lab_prompts_zh.json", "lab_generation_zh.jsonl", "zh_naive", ["zh_naive", "zh_official"])}
NAMES = {"direct": "Direct prompt (LLM only)", "naive_rag": "Naive RAG (FAISS vector, top-10)",
         "time_aware": "Time-aware hybrid, ours (top-10)", "tarag_official": "Official TARAG retrieval (top-10)",
         "en_ours": "English question, ours (top-10)", "bn_ours": "Bangla question, same records as English",
         "bn_bge_m3": "Bangla question, BGE-M3 Bangla search",
         "zh_naive": "Chinese, Naive RAG (BGE-M3 dense, top-10)", "zh_official": "Chinese, official TARAG (top-10)"}


def bangla_share(text):
    letters = [ch for ch in text if ch.isalpha()]
    return sum("\u0980" <= ch <= "\u09ff" for ch in letters) / len(letters) if letters else 0.0
MODELS = ["deepseek-r1:1.5b", "deepseek-r1:7b", "deepseek-r1:14b"]


def bootstrap_gap(a, b, n=2000, seed=0):
    """95% interval of mean(a - b) over paired questions."""
    rnd = random.Random(seed)
    d = [x - y for x, y in zip(a, b)]
    means = sorted(sum(rnd.choice(d) for _ in d) / len(d) for _ in range(n))
    return round(sum(d) / len(d), 4), round(means[int(0.025 * n)], 4), round(means[int(0.975 * n)], 4)


def main(run="big"):
    prompt_file, gen_file, BASE, METHODS = RUNS[run]
    prompts = json.loads((ROOT / "lab" / prompt_file).read_text(encoding="utf-8"))
    info = {(p["method"], p["id"]): p for p in prompts}
    qinfo = {p["id"]: p for p in prompts}
    global prf
    if run == "zh":                                   # Chinese records and Chinese matcher
        from eval.f1_pesticide_zh import prf
        zh = {d["doc"]: d["answer"] for d in json.loads((C.RAW / "docs.zh.json").read_text(encoding="utf-8"))}
        gold = {i: " ".join(zh[g] for g in p["gold"] if g in zh) for i, p in qinfo.items()}
    else:
        docs = pd.read_parquet(C.PROCESSED / "documents.parquet").set_index("doc")
        gold = {i: " ".join(docs.loc[g, "answer"] for g in p["gold"] if g in docs.index) for i, p in qinfo.items()}

    f1 = {}
    rows = []
    lines = []                                       # lab file + home file (1.5B run at home: *_home.jsonl)
    for f in sorted(C.RESULTS.glob(gen_file.replace(".jsonl", "*.jsonl"))):
        lines += f.read_text(encoding="utf-8-sig").splitlines()
    seen = set()
    for line in lines:
        line = line.strip().lstrip("﻿")
        if not line:
            continue
        o = json.loads(line)
        if (o["model"], o["method"], o["id"]) in seen:
            continue
        seen.add((o["model"], o["method"], o["id"]))
        a = clean(o.get("answer") or "")
        r = prf(a, gold[o["id"]])
        if r is None:                                 # gold record has no pesticide in this language
            continue
        f1[(o["model"], o["method"], o["id"])] = r[2]
        p = info[(o["method"], o["id"])]
        rows.append({"model": o["model"], "method": o["method"], "id": o["id"], "time_category": p["time_category"],
                     "gold_in_top10": p["correct_in_top10"], "precision": round(r[0], 4), "recall": round(r[1], 4),
                     "f1": round(r[2], 4), "not_found": NOT_FOUND[:40] in a, "bangla_share": round(bangla_share(a), 3),
                     "seconds": o.get("seconds")})

    out = {"questions": len(qinfo), "retrieval": {}, "generation": []}
    for m in METHODS:
        ps = [p for p in prompts if p["method"] == m and p["retrieved"]]
        if not ps:
            continue
        out["retrieval"][m] = {
            "gold_at_rank1": round(sum(p["retrieved"][:1] != [] and p["retrieved"][0] in p["gold"] for p in ps) / len(ps), 4),
            "gold_in_top10": round(sum(bool(p["correct_in_top10"]) for p in ps) / len(ps), 4)}

    print(f"{'model':18s} {'method':36s} {'n':>4s} {'F1@10':>7s}   cat1    cat2    cat3    cat4   gap vs {BASE} [95% CI]")
    for model in MODELS:
        for m in METHODS:
            ids = sorted(i for (mm, me, i) in f1 if mm == model and me == m)
            if not ids:
                continue
            mean = sum(f1[(model, m, i)] for i in ids) / len(ids)
            cats = {}
            for c in (1, 2, 3, 4):
                ci = [i for i in ids if qinfo[i]["time_category"] == c]
                cats[c] = round(sum(f1[(model, m, i)] for i in ci) / len(ci), 4) if ci else None
            gap = None
            if m != BASE:
                both = [i for i in ids if (model, BASE, i) in f1]
                if both:
                    gap = bootstrap_gap([f1[(model, m, i)] for i in both], [f1[(model, BASE, i)] for i in both])
            out["generation"].append({"model": model, "method": NAMES[m], "n": len(ids), "F1@10": round(mean, 4),
                                      "by_time_category": cats, f"gap_vs_{BASE}_mean_low_high": gap,
                                      "mean_bangla_share": round(sum(r["bangla_share"] for r in rows if r["model"] == model
                                                                     and r["method"] == m) / len(ids), 3)})
            cat_s = "  ".join(f"{cats[c]:.3f}" if cats[c] is not None else "  -  " for c in (1, 2, 3, 4))
            print(f"{model:18s} {NAMES[m]:36s} {len(ids):4d} {mean:7.3f}   {cat_s}   {gap if gap else ''}")
    print("retrieval:", out["retrieval"])
    stem = {"big": "generation_f1_big", "bangla": "generation_f1_bangla", "zh": "generation_f1_zh"}[run]
    (C.RESULTS / f"{stem}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(C.RESULTS / f"{stem}_per_question.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "big")
