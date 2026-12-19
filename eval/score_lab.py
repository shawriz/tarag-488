"""Scores the lab run (results/lab_generation.jsonl) and the Groq run (results/llm_comparison.json)
in the same way as TARAG Table 4: F1@10 of pesticide + dosage, per model and method.

Run:  python eval/score_lab.py
Output: results/generation_f1.json (+ printed table)
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from eval.common import load_set
from eval.f1_pesticide import prf, summary
from pipeline.rag import NOT_FOUND, clean

docs = pd.read_parquet(C.PROCESSED / "documents.parquet").set_index("doc")
gold = {q["id"]: " ".join(docs.loc[r, "answer"] for r in q["relevant"] if r in docs.index)
        for q in load_set("test_queries_30.json")}
METHOD_NAME = {"direct": "Direct prompt (LLM-only)", "naive_rag": "Naive RAG (vector, top-10)",
               "tarag_lite": "Time-aware RAG, ours (top-10)", "rag": "Time-aware RAG, ours (top-5)",
               "llm_only": "Direct prompt (LLM-only)"}


def add(table, model, method, qid, answer, seconds=None, extra=None):
    a = clean(answer)
    row = table[(model, method)]
    row["f1"].append(prf(a, gold[qid]))
    row["empty"] += not a.strip()
    row["not_found"] += NOT_FOUND[:40] in a
    if seconds is not None:
        row["sec"].append(seconds)


def main():
    table = defaultdict(lambda: {"f1": [], "empty": 0, "not_found": 0, "sec": []})
    lab = C.RESULTS / "lab_generation.jsonl"
    if lab.exists():
        for line in lab.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip().lstrip("﻿")
            if line:
                o = json.loads(line)
                add(table, o["model"], o["method"], o["id"], o.get("answer") or "", o.get("seconds"))
    for f in sorted(C.RESULTS.glob("llm_comparison*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        tag = d["meta"]["llm_model"] + (" (run 1)" if "run1" in f.name else "")
        for i in d["items"]:
            add(table, tag, "rag", i["id"], i["rag_answer"])
            add(table, tag, "llm_only", i["id"], i["llm_only_answer"])
    out = []
    for (model, method), row in sorted(table.items()):
        s = summary(row["f1"])
        s.update({"model": model, "method": METHOD_NAME.get(method, method), "answers": len(row["f1"]),
                  "empty": row["empty"], "not_found": row["not_found"],
                  "mean_seconds": round(sum(row["sec"]) / len(row["sec"]), 1) if row["sec"] else None})
        out.append(s)
        print(f"{model:28s} {s['method']:32s} F1@10 {s.get('F1@10', '-')!s:7} "
              f"P {s.get('P@10', '-')!s:7} R {s.get('R@10', '-')!s:7} n={s['answers']} "
              f"empty={s['empty']} notfound={s['not_found']} sec={s['mean_seconds']}")
    (C.RESULTS / "generation_f1.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
