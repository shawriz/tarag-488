"""v2 step 5 (PC): final v2 results -> results_v2/v2_results.md and results_v2/v2_results.json

Generation (v2 answers from Kaggle, results_v2/lab_generation_v2*.jsonl; prompts results_v2/lab_prompts_v2.json):
  DeepSeek-R1 1.5B / 7B / 14B x naive_rag / time_aware / tarag_official on the 80 ids, direct on the 40 ids
  (eval/lab_4h_subset_ids.json), same settings as the lab run.
  Metrics: F1@10 (eval/f1_pesticide.py, unchanged) and number-only F1 (eval/f1_numbers.py, unchanged), against the
  v2 English text of the gold record. Gaps vs Naive RAG (same model, same questions): paired bootstrap 95% CI,
  2,000 resamples. Direct is compared with Naive RAG on the 40 Direct ids.
Every table is given for ALL items and again for PASSED-ONLY items (question and gold record passed the automatic
translation checks; flag v2_check_failed). Failed items are kept in "all items", never dropped or replaced by v1 text.
Reference columns (no re-run):
  v1 = old English numbers from results/final_generation_table.json (official = "lab lists, tie noise possible")
  paper = TARAG Table 4 (data/v2/paper_table4.json)
Also: Chinese reference rows (old Chinese run), retrieval summary (results_v2/retrieval_v2.json), translation checks.
Run:  python v2/s5_v2_results.py        (then python v2/s5b_figures.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v2 import DATA_V2, PROC_V2, RES_V2, ROOT, paired_ci, read_json, read_jsonl, write_json

import pandas as pd                                  # noqa: E402
from eval import f1_numbers as NUMS                  # noqa: E402
from eval import f1_pesticide as EN                  # noqa: E402
from pipeline.rag import clean                       # noqa: E402

MODELS = ["deepseek-r1:1.5b", "deepseek-r1:7b", "deepseek-r1:14b"]
NAMES = {"direct": "Direct prompt (no records)", "naive_rag": "Naive RAG (FAISS vector)",
         "time_aware": "Time-aware hybrid (ours)", "tarag_official": "Official TARAG retrieval"}
# old v1 rows in results/final_generation_table.json use the same method names
V1_TABLES = {("F1@10", "rag"): "English RAG", ("F1@10", "direct"): "English Direct",
             ("number-only F1", "rag"): "English RAG, number-only F1 (check that it agrees with the name matcher)"}
PAPER_ROW = {"direct": "Direct prompt", "naive_rag": "Naive RAG", "tarag_official": "TARAG"}


def answers():
    out = {}
    for f in sorted(RES_V2.glob("lab_generation_v2*.jsonl")):
        if "before_merge" in f.name or "smoke" in f.name:
            continue
        for o in read_jsonl(f):
            out.setdefault((o["model"], o["method"], o["id"]), o)
    return out


def v1_reference(metric, kind):
    f = ROOT / "results" / "final_generation_table.json"
    t = read_json(f).get(V1_TABLES.get((metric, kind), ""), {}) if f.exists() else {}
    inv = {v: k for k, v in NAMES.items()}
    return {(r["model"], inv.get(r["method"])): r["F1@10"] for r in t.get("rows", [])}, t.get("questions")


def table(title, methods, ids_all, ans, ret, gold, prf, metric, kind, paper):
    # models with at least one answer (a Kaggle run that stopped early still gives the finished models)
    models = [m for m in MODELS if any(k[0] == m for k in ans)]
    ids = sorted(i for i in ids_all if models and all((m, me, i) in ans for m in models for me in methods)
                 and all((me, i) in ret for me in methods) and prf("", gold.get(i, "")) is not None)
    if not ids:
        return {"title": title, "questions": 0, "rows": []}, [f"## {title}: no answers yet", ""], {}
    v1, v1n = v1_reference(metric, kind)
    cats = {c: sum(ret[(methods[0], i)]["time_category"] == c for i in ids) for c in (1, 2, 3, 4)}
    md = [f"## {title}: {len(ids)} questions (time category 1/2/3/4: {cats[1]}/{cats[2]}/{cats[3]}/{cats[4]})", "",
          f"| Model | Method | {metric} | P | R | gold in top-10 | vs Naive RAG [95% CI] | empty | mean s | "
          f"v1 reference ({v1n or '-'} q) |" + (" paper Table 4 |" if paper else ""),
          "|---|---|---|---|---|---|---|---|---|---|" + ("---|" if paper else "")]
    rows, per_q = [], {}
    if len(models) < len(MODELS):
        md.insert(1, f"NOTE: answers only for {', '.join(models)} (the Kaggle run is not complete).")
    for m in models:
        f1 = {}
        for me in methods:
            sc = [prf(clean(ans[(m, me, i)].get("answer") or ""), gold[i]) for i in ids]
            f1[me] = [s[2] for s in sc]
            g10 = (round(sum(bool(ret[(me, i)]["correct_in_top10"]) for i in ids) / len(ids), 3)
                   if me != "direct" else None)
            gap = paired_ci(f1[me], f1["naive_rag"]) if me != "naive_rag" and "naive_rag" in f1 else None
            empty = sum(not clean(ans[(m, me, i)].get("answer") or "").strip() for i in ids)
            secs = [ans[(m, me, i)].get("seconds") or 0 for i in ids]
            ref = v1.get((m, me))
            pap = paper.get(PAPER_ROW.get(me, ""), {}).get(m) if paper else None
            row = {"model": m, "method": me, "method_name": NAMES[me], "n": len(ids),
                   "F1": round(sum(f1[me]) / len(ids), 3), "P": round(sum(s[0] for s in sc) / len(sc), 3),
                   "R": round(sum(s[1] for s in sc) / len(sc), 3), "gold_in_top10": g10, "gap_vs_naive": gap,
                   "empty": empty, "mean_seconds": round(sum(secs) / len(secs), 1), "v1_reference": ref,
                   "paper_table4": None if pap is None else round(pap / 100, 4)}
            rows.append(row)
            per_q[(m, me)] = f1[me]
            v1s = "-" if ref is None else f"{ref:.3f}" + (" (lab lists, tie noise possible)" if me == "tarag_official" else "")
            md.append(f"| {m.split(':')[1]} | {NAMES[me]} | {row['F1']:.3f} | {row['P']:.3f} | {row['R']:.3f} | "
                      f"{g10 if g10 is not None else '-'} | "
                      f"{f'{gap[0]:+.3f} [{gap[1]:+.3f}, {gap[2]:+.3f}]' if gap else '(baseline)'} | {empty} | "
                      f"{row['mean_seconds']} | {v1s} |" + (f" {'-' if pap is None else f'{pap / 100:.3f}'} |" if paper else ""))
    return {"title": title, "questions": len(ids), "ids": ids, "per_category": cats, "rows": rows}, md + [""], per_q


def main():
    ids = read_json(ROOT / "eval" / "lab_4h_subset_ids.json")
    ans = answers()
    prompts = read_json(RES_V2 / "lab_prompts_v2.json")
    ret = {(p["method"], p["id"]): p for p in prompts}
    docs = pd.read_parquet(PROC_V2 / "documents.parquet").set_index("doc")
    gold = {p["id"]: " ".join(docs.loc[g, "answer"] for g in p["gold"] if g in docs.index) for p in prompts}
    pf = DATA_V2 / "paper_table4.json"
    paper = read_json(pf)["rows"] if pf.exists() else {}
    result = {"answers_found": len(ans), "tables": {}}
    md = ["# v2 results (new consistent English translation of TAQA)", "",
          "Generation: DeepSeek-R1 1.5B / 7B / 14B (Ollama Q4_K_M, think on, temperature 0.6, num_predict 2048, "
          "num_ctx 8192), top-10 records, same prompt templates as the v1 lab run, on Kaggle 2x T4.",
          "F1@10 = eval/f1_pesticide.py and number-only F1 = eval/f1_numbers.py (both unchanged), against the v2 "
          "English text of the gold record. Gap vs Naive RAG: same model, same questions, paired bootstrap 95% CI "
          "(2,000 resamples).",
          "v1 reference = old English numbers from results/final_generation_table.json (not re-run; scored against "
          "the v1 English gold text). Official v1 = lab lists, tie noise possible (the official re-rank has many "
          "tied scores, so its lists depend on the machine). Paper = TARAG Table 4 (data/v2/paper_table4.json; "
          "the paper's setup differs: its own hardware and matcher).",
          f"Answers found: {len(ans)} (expected 840).", ""]
    per = {}
    rag = ["naive_rag", "time_aware", "tarag_official"]
    passed = {q["id"] for q in read_json(DATA_V2 / "lab_big_160_v2.json") if q.get("v2_passed_only", True)}
    rag_p = [i for i in ids["en_zh_ids"] if i in passed]
    dir_p = [i for i in ids["direct_ids"] if i in passed]
    for title, methods, pool, prf, metric, kind in (
            ("Generation, F1@10 (pesticide + dosage)", rag, ids["en_zh_ids"], EN.prf, "F1@10", "rag"),
            ("Generation, number-only F1", rag, ids["en_zh_ids"], NUMS.prf, "number-only F1", "rag"),
            ("Direct prompt vs Naive RAG, F1@10", ["naive_rag", "direct"], ids["direct_ids"], EN.prf, "F1@10", "direct"),
            ("Direct prompt vs Naive RAG, number-only F1", ["naive_rag", "direct"], ids["direct_ids"], NUMS.prf,
             "number-only F1", "direct"),
            ("PASSED-ONLY: Generation, F1@10 (pesticide + dosage)", rag, rag_p, EN.prf, "F1@10", "rag"),
            ("PASSED-ONLY: Generation, number-only F1", rag, rag_p, NUMS.prf, "number-only F1", "rag"),
            ("PASSED-ONLY: Direct prompt vs Naive RAG, F1@10", ["naive_rag", "direct"], dir_p, EN.prf, "F1@10", "direct")):
        out = table(title, methods, pool, ans, ret, gold, prf, metric, kind, paper if metric == "F1@10" else {})
        result["tables"][title] = out[0]
        md += out[1]
        per[title] = out[2]

    f = per.get("Generation, F1@10 (pesticide + dosage)", {})
    if ("deepseek-r1:14b", "naive_rag") in f and ("deepseek-r1:1.5b", "time_aware") in f:
        md += ["## Small model + better retrieval vs 14B + Naive RAG (paper: TARAG 1.5B 54.03% > Naive RAG 14B 51.22%)", "",
               "| Comparison (v2) | F1 small model | F1 Naive 14B | difference [95% CI] | holds? |", "|---|---|---|---|---|"]
        claim = {}
        for sm in ("deepseek-r1:1.5b", "deepseek-r1:7b"):
            for me in ("tarag_official", "time_aware", "naive_rag"):
                if (sm, me) not in f:
                    continue
                a, b = f[(sm, me)], f[("deepseek-r1:14b", "naive_rag")]
                ci = paired_ci(a, b)
                holds = "yes (CI above 0)" if ci[1] > 0 else ("no (CI below 0)" if ci[2] < 0 else "not shown (CI includes 0)")
                key = me if sm.endswith("1.5b") else f"{me}_7b"
                claim[key] = {"model": sm, "method": me, "small": round(sum(a) / len(a), 3),
                              "small_1.5b" if sm.endswith("1.5b") else "small_7b": round(sum(a) / len(a), 3),
                              "naive_14b": round(sum(b) / len(b), 3), "diff_ci": ci, "holds": holds}
                md.append(f"| {NAMES[me]} {sm.split(':')[1].upper()} vs Naive RAG 14B | {sum(a)/len(a):.3f} | "
                          f"{sum(b)/len(b):.3f} | {ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}] | {holds} |")
        result["small_vs_naive14b"] = claim
        md.append("")

    ft = ROOT / "results" / "final_generation_table.json"
    zh = read_json(ft).get("Chinese") if ft.exists() else None
    if zh:
        result["chinese_reference"] = zh
        md += [f"## Chinese reference (old run in the original Chinese, {zh['questions']} of the same questions, "
               "Chinese matcher; official = lab lists)", "", "| Model | Method | F1@10 | gold in top-10 |", "|---|---|---|---|"]
        md += [f"| {r['model'].split(':')[1]} | {r['method']} | {r['F1@10']:.3f} | {r['gold_in_top10']} |" for r in zh["rows"]]
        md.append("")

    rs = RES_V2 / "retrieval_v2.json"
    if rs.exists():
        r = read_json(rs)
        md += ["## Retrieval summary (full tables: results_v2/retrieval_v2.md)", "",
               "| Set | Method | R@1 | R@10 | MRR | nDCG@20 | R@1 vs Naive [95% CI] | v1 reference R@1 |",
               "|---|---|---|---|---|---|---|---|"]
        for s, v1 in (("test2000", r.get("v1_reference_test2000", {})), ("lab160", r.get("v1_reference_lab160", {})),
                      ("test2000_passed_only", {}), ("lab160_passed_only", {})):
            if s not in r:
                continue
            for n, row in r[s].items():
                m, g = row["v2"], row.get("gap_vs_naive", {}).get("R@1")
                ref = v1.get(n)
                nd = "-" if m.get("nDCG@20") is None else f"{m['nDCG@20']:.3f}"
                gs = f"{g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]" if g else "(baseline)"
                rs1 = "-" if not ref else f"{ref['R@1']:.3f}{ref.get('note', '')}"
                md.append(f"| {s} | {n} | {m['R@1']:.3f} | {m['R@10']:.3f} | {m['MRR']:.3f} | {nd} | {gs} | {rs1} |")
        for n, m in r.get("chinese_reference_lab160", {}).items():
            md.append(f"| lab160 | {n} (reference) | {m['R@1']:.3f} | {m['R@10']:.3f} | {m['MRR@10']:.3f} | - | - | - |")
        md.append("")

    ts = RES_V2 / "translation_stats.json"
    if ts.exists():
        t = read_json(ts)
        k = t.get("kaggle_check_stats", {})
        md += ["## Translation (v2)", "", f"- Model: {t.get('translation_model')}"]
        for part in ("records", "questions"):
            if part in k:
                x = k[part]
                md.append(f"- {part}: {x['items']} items, passed automatic checks {x['pass_rate']:.1%} "
                          f"({x['passed_first_try']} first try, {x['passed_after_retry']} after retry, "
                          f"{x['failed_after_retry']} failed)")
        g = t.get("glossary", {})
        if g:
            md.append(f"- Pest-name glossary: {g.get('unique_chinese_names')} names; records whose old v1 English name "
                      f"differs from the glossary name: {g.get('records_v1_name_differs_from_glossary')} of "
                      f"{g.get('records_with_name')}")
        d = t.get("gold_pest_name_written_in_question", {})
        for s, x in d.items():
            md.append(f"- {s}: gold record's pest name written word for word in the question: v1 "
                      f"{x['v1_gold_name_in_question']:.1%}, v2 {x['v2_gold_name_in_question']:.1%}")
        md.append("")
    tq = RES_V2 / "translation_quality.json"
    if tq.exists():
        q = read_json(tq)["summary"]
        md += ["Judge check (gpt-oss-120b, 50 random records + 50 random questions):", "",
               "| Items | meaning | pest | time | numbers | all ok |", "|---|---|---|---|---|---|"]
        md += [f"| {k} | {v['meaning_ok']:.2f} | {v['pest_ok']:.2f} | {v['time_ok']:.2f} | {v['numbers_ok']:.2f} | "
               f"{v['all_ok']:.2f} |" for k, v in q.items()]
        md.append("")
    write_json(RES_V2 / "v2_results.json", result)
    (RES_V2 / "v2_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
