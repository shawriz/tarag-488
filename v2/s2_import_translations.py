"""v2 step 2b (PC): turns the Kaggle translation output into the v2 data files.

Put the files downloaded from the Kaggle Output tab into kaggle_v2/from_kaggle/ first: either v2_records.jsonl +
v2_questions.jsonl (one full run) or the _part1 and _part2 files (two runs), plus translate_stats*.json and run_info*.json.
Output (all new files, nothing old is changed):
  data/v2/docs.en_v2.json                    v2 records, same order and same doc ids as docs.zh/docs.en
  data/v2/test_2000_v2.json, dev_600_v2.json, lab_big_160_v2.json, test_queries_30_v2.json
        same items, ids, gold and time_category as eval/*.json; "query" = v2 English, "query_v1" = old one,
        "query_zh" = Chinese, "reference_answer" = the v2 text of the gold record
  results_v2/translation_stats.json          automatic-check pass rates + how often the gold record's
        pest name appears word for word in the question (v1 vs v2; a diagnostic computed after translation)
Run:  python v2/s2_import_translations.py
"""
import collections
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v2 import (DATA_V2, DOCS_EN_V2, GLOSSARY, KAGGLE_V2, QUESTION_MAP, QUESTIONS_ZH, RES_V2, ROOT, SETS,
                       read_json, read_jsonl, write_json)

IN = KAGGLE_V2 / "from_kaggle"


def _stats(rows):
    rows = list(rows)
    n = len(rows) or 1
    return {"items": len(rows), "passed_first_try": sum(not r["first_try_problems"] for r in rows),
            "passed_after_retry": sum(r["retried"] and r["passed"] for r in rows),
            "failed_after_retry": sum(not r["passed"] for r in rows),
            "pass_rate": round(sum(r["passed"] for r in rows) / n, 4)}


def latest(rows, key):
    out = {}
    for r in rows:
        out[r[key]] = r          # the last row wins (a later run may have redone an item)
    return out


def main():
    rec_files = [f for f in sorted(IN.glob("v2_records*.jsonl")) if "smoke" not in f.name]
    q_files = [f for f in sorted(IN.glob("v2_questions*.jsonl")) if "smoke" not in f.name]
    if not rec_files or not q_files:
        sys.exit(f"Put the v2_records / v2_questions .jsonl files from Kaggle into {IN} first.")
    zh = read_json(ROOT / "data" / "raw" / "docs.zh.json")
    en1 = read_json(ROOT / "data" / "raw" / "docs.en.json")
    gl = read_json(GLOSSARY)
    recs = latest([r for f in rec_files for r in read_jsonl(f)], "doc")
    qs = latest([r for f in q_files for r in read_jsonl(f)], "src")
    qzh = read_json(QUESTIONS_ZH)
    qmap = read_json(QUESTION_MAP)
    miss_r = [d["doc"] for d in zh if d["doc"] not in recs]
    miss_q = [k for k in qzh if k not in qs]
    if miss_r or miss_q:
        sys.exit(f"Not complete yet: {len(miss_r)} records and {len(miss_q)} questions missing. "
                 "Run the Kaggle notebook again with the old output added as input (README_V2.md).")

    docs = []
    for d in zh:
        r = recs[d["doc"]]
        name = gl[d["disease"].strip()]["en"] if d["disease"].strip() else ""
        # items that failed the automatic checks after all attempts are KEPT (never dropped, never v1 text) and flagged
        docs.append({"doc": d["doc"], "disease": name, "time": r["time"], "answer": r["answer"],
                     "v2_check_failed": bool(r.get("v2_check_failed", not r["passed"]))})
    write_json(DOCS_EN_V2, docs)
    v2_by_doc = {d["doc"]: d for d in docs}
    v1_by_doc = {d["doc"]: d for d in en1}

    diag = {}
    for name, fname in SETS.items():
        items = read_json(ROOT / "eval" / fname)
        out = []
        for row in qmap[name]:
            q = dict(items[row["idx"]])
            t = qs[row["src"]]
            q["query_v1"], q["query"], q["query_zh"] = q["query"], t["query"], t["query_zh"]
            q["translation_passed_checks"] = t["passed"]
            gold_ids = q.get("gold") or q.get("relevant") or []
            q["v2_check_failed"] = bool(t.get("v2_check_failed", not t["passed"]))
            # passed-only subset: the question AND its gold record(s) passed the checks
            q["v2_passed_only"] = (not q["v2_check_failed"]) and all(not v2_by_doc[g]["v2_check_failed"]
                                                                       for g in gold_ids if g in v2_by_doc)
            gold = q.get("gold") or q.get("relevant")
            if "reference_answer" in q and gold:
                q["reference_answer_v1"] = q["reference_answer"]
                q["reference_answer"] = " ".join(v2_by_doc[g]["answer"] for g in gold if g in v2_by_doc)
            out.append(q)
        stem = Path(fname).stem
        write_json(DATA_V2 / f"{stem}_v2.json", out)
        # diagnostic: is the gold record's pest name written word for word inside the question?
        def has(qtext, doc, by):
            n = by[doc]["disease"].strip().lower()
            return bool(n) and n in qtext.lower()
        g = [(q, (q.get("gold") or q.get("relevant"))[0]) for q in out]
        diag[name] = {"questions": len(out),
                      "v1_gold_name_in_question": round(sum(has(q["query_v1"], d, v1_by_doc) for q, d in g) / len(g), 4),
                      "v2_gold_name_in_question": round(sum(has(q["query"], d, v2_by_doc) for q, d in g) / len(g), 4),
                      "v2_translation_passed_checks": round(sum(q["translation_passed_checks"] for q in out) / len(out), 4),
                      "v2_passed_only_questions": sum(q["v2_passed_only"] for q in out)}
        print(f"{name:12s} {len(out)} questions -> {stem}_v2.json  {diag[name]}")

    ks = {f.stem: read_json(f) for f in sorted(IN.glob("translate_stats*.json")) if "smoke" not in f.name}
    ks = ks.get("translate_stats") or {"records": _stats(recs.values()), "questions": _stats(qs.values()), "runs": ks}
    infos = [read_json(f) for f in sorted(IN.glob("run_info*.json")) if "smoke" not in f.name]
    info = {"model": ", ".join(sorted({i.get("model", "") for i in infos}))}
    models = collections.Counter(r.get("model") for r in recs.values()) + collections.Counter(q.get("model") for q in qs.values())
    stats = {"translation_model": info.get("model"), "models_in_rows": dict(models), "kaggle_check_stats": ks,
             "records_failing_checks": [r["doc"] for r in recs.values() if not r["passed"]],
             "records_v2_check_failed": sum(d["v2_check_failed"] for d in docs),
             "gold_pest_name_written_in_question": diag}
    # the pesticide glossary actually used by the translator (made on Kaggle: Groq+Gemini agreed names + Qwen for the rest)
    pg = IN / "pesticide_glossary_v2.json"
    if pg.exists():
        used = read_json(pg)
        write_json(DATA_V2 / "pesticide_glossary_v2.json", used)
        stats["pesticide_glossary_used"] = dict(collections.Counter(v["source"] for v in used.values()))
        print("Pesticide glossary used:", stats["pesticide_glossary_used"], "-> data/v2/pesticide_glossary_v2.json")
    else:
        print("Note: pesticide_glossary_v2.json not found in kaggle_v2/from_kaggle (copy it from the Kaggle Output).")
    gs = RES_V2 / "glossary_stats.json"
    if gs.exists():
        g = read_json(gs)
        stats["glossary"] = {k: v for k, v in g.items() if k != "english_names_shared_by_2plus_chinese_names"}
    write_json(RES_V2 / "translation_stats.json", stats)
    print("Saved", DOCS_EN_V2, "and results_v2/translation_stats.json")
    print("Model(s) used:", dict(models))


if __name__ == "__main__":
    main()
