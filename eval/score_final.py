"""Final generation table (10 Dec): all lab + home runs together, every comparison on the SAME questions.

For each question set, a question is used only if every model in the table has an answer for every
method of that table (so 1.5B, 7B and 14B are compared on identical questions).
  English RAG  : naive_rag / time_aware / tarag_official     (80 shared questions; 14B also on ~148)
  English Direct: direct                                      (40 shared questions)
  Chinese      : zh_naive / zh_official                      (80)
  Bangla       : en_ours / bn_ours / bn_bge_m3               (60)
Metric: F1@10 of pesticide + dosage (eval/f1_pesticide.py v2; Chinese: eval/f1_pesticide_zh.py).
Number-only F1 (eval/f1_numbers.py): strength % + dose only, Bangla digits converted; used because
7B/14B answer Bangla questions in Bangla script, which the English name matcher cannot read.
Gaps: paired bootstrap 95% interval (2,000 resamples) against the first method of each table.
Run:  python eval/score_final.py      Output: results/final_generation_table.json and .md
"""
import json
import re
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C
import pandas as pd
from eval import f1_pesticide as EN
from eval import f1_pesticide_zh as ZH
from eval import f1_numbers as NUMS
from pipeline.rag import NOT_FOUND, clean

MODELS = ["deepseek-r1:1.5b", "deepseek-r1:7b", "deepseek-r1:14b"]
SETS = {
    "English RAG": ("lab_generation_big", "lab_prompts_big.json", "en", ["naive_rag", "time_aware", "tarag_official"], MODELS),
    "English RAG, 14B vs 1.5B (more questions)": ("lab_generation_big", "lab_prompts_big.json", "en",
                                                  ["naive_rag", "time_aware", "tarag_official"], ["deepseek-r1:1.5b", "deepseek-r1:14b"]),
    "English Direct": ("lab_generation_big", "lab_prompts_big.json", "en", ["direct"], MODELS),
    "Chinese": ("lab_generation_zh", "lab_prompts_zh.json", "zh", ["zh_naive", "zh_official"], MODELS),
    "Bangla": ("lab_generation_bangla", "lab_prompts_bangla.json", "en", ["en_ours", "bn_ours", "bn_bge_m3"], MODELS),
    "Bangla, number-only F1 (fair for Bangla-script answers)": ("lab_generation_bangla", "lab_prompts_bangla.json", "num",
                                                               ["en_ours", "bn_ours", "bn_bge_m3"], MODELS),
    "Bangla, answers translated to English (name + number F1)": ("lab_generation_bangla", "lab_prompts_bangla.json", "bn_tr",
                                                                 ["en_ours", "bn_ours", "bn_bge_m3"], MODELS),
    "Bangla v2 prompt (names and numbers kept in English), name + number F1": ("lab_generation_bangla", "lab_prompts_bangla.json",
                                                                               "en", ["en_ours", "bn_ours_v2", "bn_bge_m3_v2"], MODELS),
    "Bangla v2 prompt, number-only F1 (check)": ("lab_generation_bangla", "lab_prompts_bangla.json", "num",
                                                ["en_ours", "bn_ours_v2", "bn_bge_m3_v2"], MODELS),
    "Bangla v1 vs v2 prompt, same records (1.5B + 14B), name + number F1": ("lab_generation_bangla", "lab_prompts_bangla.json", "en",
        ["en_ours", "bn_ours", "bn_ours_v2"], ["deepseek-r1:1.5b", "deepseek-r1:14b"]),
    "Bangla v1 vs v2 prompt, same records (1.5B + 14B), number-only F1": ("lab_generation_bangla", "lab_prompts_bangla.json", "num",
        ["en_ours", "bn_ours", "bn_ours_v2"], ["deepseek-r1:1.5b", "deepseek-r1:14b"]),
    "Bangla v1 vs v2 prompt, same records (all 3 models), name + number F1": ("lab_generation_bangla", "lab_prompts_bangla.json", "en",
        ["en_ours", "bn_ours", "bn_ours_v2"], MODELS),
    "English RAG, number-only F1 (check that it agrees with the name matcher)": ("lab_generation_big", "lab_prompts_big.json", "num",
                                                                                ["naive_rag", "time_aware", "tarag_official"], MODELS),
}
NAMES = {"naive_rag": "Naive RAG (FAISS vector)", "time_aware": "Time-aware hybrid (ours)",
         "tarag_official": "Official TARAG retrieval", "direct": "Direct prompt (no records)",
         "zh_naive": "Naive RAG (BGE-M3, Chinese)", "zh_official": "Official TARAG (Chinese)",
         "en_ours": "English question, ours", "bn_ours": "Bangla question, same records",
         "bn_bge_m3": "Bangla question, BGE-M3 search",
         "bn_ours_v2": "Bangla question, same records, v2 prompt", "bn_bge_m3_v2": "Bangla question, BGE-M3 search, v2 prompt"}


def load_answers(stem):
    out = {}
    for f in sorted(C.RESULTS.glob(f"{stem}*.jsonl")):
        for line in f.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip().lstrip("﻿")
            if line:
                o = json.loads(line)
                out.setdefault((o["model"], o["method"], o["id"]), o)
    return out


def gap_ci(a, b, n=2000):
    rnd = random.Random(0)
    d = [x - y for x, y in zip(a, b)]
    ms = sorted(sum(rnd.choice(d) for _ in d) / len(d) for _ in range(n))
    return round(sum(d) / len(d), 3), round(ms[int(0.025 * n)], 3), round(ms[int(0.975 * n)], 3)


def main():
    docs = pd.read_parquet(C.PROCESSED / "documents.parquet").set_index("doc")
    zh_docs = {d["doc"]: d["answer"] for d in json.loads((C.RAW / "docs.zh.json").read_text(encoding="utf-8"))}
    result, md = {}, ["# Final generation results (F1@10 of pesticide + dosage)", ""]
    for title, (stem, pfile, lang, methods, models) in SETS.items():
        prompts = json.loads((ROOT / "lab" / pfile).read_text(encoding="utf-8"))
        if any(me.endswith("_v2") for me in methods):
            prompts += json.loads((ROOT / "lab" / "lab_prompts_bangla_v2.json").read_text(encoding="utf-8"))
        info = {}
        for p in prompts:
            info.setdefault(p["id"], p)
        ret = {(p["method"], p["id"]): p for p in prompts}
        ans = load_answers(stem)
        prf = {"zh": ZH.prf, "num": NUMS.prf}.get(lang, EN.prf)
        if lang == "bn_tr":                          # Bangla answers -> English translation (eval/translate_bangla_answers.py)
            tr_file = C.RESULTS / "bangla_answers_en_v2.json"
            if not tr_file.exists():
                continue
            tr = json.loads(tr_file.read_text(encoding="utf-8"))
            extra = C.RESULTS / "bangla_answers_en_v2_1.5b.json"           # 1.5B answers, translated by gpt-oss-20b
            if extra.exists():
                tr.update(json.loads(extra.read_text(encoding="utf-8")))
            for (m, me, i), o in list(ans.items()):
                if me != "en_ours":
                    key = f"{m}|{me}|{i}"
                    if key in tr:          # "1:1000" -> "1000-fold" (translator sometimes writes ratios)
                        txt = re.sub(r"\b1\s?:\s?(\d[\d,]{1,})(?!\s?:)", r"\1-fold", tr[key])
                        ans[(m, me, i)] = {**o, "answer": txt}
                    else:
                        del ans[(m, me, i)]
        gold = {i: " ".join((zh_docs.get(g, "") if lang == "zh" else (docs.loc[g, "answer"] if g in docs.index else ""))
                            for g in p["gold"]) for i, p in info.items()}
        ids = sorted(i for i in info if all((m, me, i) in ans for m in models for me in methods)
                     and all((me, i) in ret for me in methods)
                     and prf("", gold[i]) is not None)
        if not ids:                                   # e.g. the Bangla v2 home run has not finished yet
            print(title, 0)
            md += [f"## {title}: no shared questions yet", ""]
            continue
        cats = {c: sum(info[i]["time_category"] == c for i in ids) for c in (1, 2, 3, 4)}
        rows = []
        md += [f"## {title}: {len(ids)} questions (time category 1/2/3/4: {cats[1]}/{cats[2]}/{cats[3]}/{cats[4]})", "",
               "| Model | Method | F1@10 | P | R | gold in top-10 | gap vs first [95% CI] | empty | mean s |",
               "|---|---|---|---|---|---|---|---|---|"]
        for model in models:
            base = None
            for me in methods:
                sc = [prf(clean(ans[(model, me, i)].get("answer") or ""), gold[i]) for i in ids]
                f1 = [s[2] for s in sc]
                if base is None:
                    base = f1
                    gap = None
                else:
                    gap = gap_ci(f1, base)
                r = ret.get((me, ids[0]), {})
                g10 = (round(sum(bool(ret[(me, i)]["correct_in_top10"]) for i in ids) / len(ids), 3)
                       if r.get("retrieved") else None)
                empty = sum(not clean(ans[(model, me, i)].get("answer") or "").strip() for i in ids)
                secs = [ans[(model, me, i)].get("seconds") or 0 for i in ids]
                row = {"model": model, "method": NAMES[me], "n": len(ids), "F1@10": round(sum(f1) / len(f1), 3),
                       "P@10": round(sum(s[0] for s in sc) / len(sc), 3), "R@10": round(sum(s[1] for s in sc) / len(sc), 3),
                       "gold_in_top10": g10, "gap_vs_first": gap, "empty": empty,
                       "mean_seconds": round(sum(secs) / len(secs), 1)}
                rows.append(row)
                md.append(f"| {model.split(':')[1]} | {row['method']} | {row['F1@10']:.3f} | {row['P@10']:.3f} | "
                          f"{row['R@10']:.3f} | {g10 if g10 is not None else '-'} | "
                          f"{(f'{gap[0]:+.3f} [{gap[1]:+.3f}, {gap[2]:+.3f}]') if gap else '-'} | {empty} | {row['mean_seconds']} |")
        md.append("")
        result[title] = {"questions": len(ids), "per_category": cats, "rows": rows}
        print(title, len(ids))
    (C.RESULTS / "final_generation_table.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (C.RESULTS / "final_generation_table.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
