"""v2 step 6 (PC): report files for Overleaf -> results_v2/report_v2/

  fig_retrieval_v2.pdf        retrieval on TAQA test 2000 (v2), R@1 and R@10; error bars = paired bootstrap 95% CI
                              of the gap vs Naive RAG drawn around the bar; black x = old v1 number (not re-run)
  fig_gen_english_v2.pdf      English generation F1@10 (v2), one panel per DeepSeek-R1 size; Direct (40 ids) +
                              Naive RAG / Time-aware (ours) / Official TARAG (80 ids); x = v1, diamond = paper Table 4
  fig_gen_english_v2_passed_only.pdf   the same on the items whose translation passed every automatic check
  tables_v2.tex               LaTeX tables (booktabs) to paste into Overleaf
  README_REPORT_V2.txt        which file replaces which table / figure
Same style as results_v2/figures (v2/s5b_figures.py): serif font, Naive #7FA7D6, Ours #2E8B57, Official #E8945A,
Direct #BDBDBD. Needs results_v2/retrieval_v2.json (V2_4) and results_v2/v2_results.json (v2/s5_v2_results.py).
Run:  python v2/s6_report_v2.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v2 import RES_V2, read_json   # noqa: E402
import s5b_figures as F                     # noqa: E402  (same colours, fonts and bar helper)

import matplotlib.pyplot as plt             # noqa: E402

OUT = RES_V2 / "report_v2"
MODELS = ["deepseek-r1:1.5b", "deepseek-r1:7b", "deepseek-r1:14b"]
RET_NAMES = {"vector (minilm)": "Naive RAG (MiniLM dense)", "bm25": "BM25", "hybrid (minilm)": "Hybrid (MiniLM)",
             "time_aware (minilm)": "Time-aware, ours (MiniLM)", "vector (bge)": "Dense (BGE-small)",
             "hybrid (bge)": "Hybrid (BGE-small)", "time_aware (bge)": "Time-aware, ours (BGE-small)",
             "official TARAG": "Official TARAG"}
FIG_RET = {"vector (minilm)": "Naive RAG\n(MiniLM)", "bm25": "BM25", "hybrid (minilm)": "Hybrid\n(MiniLM)",
           "time_aware (minilm)": "Ours\n(MiniLM)", "vector (bge)": "Dense\n(BGE)",
           "hybrid (bge)": "Hybrid\n(BGE)", "time_aware (bge)": "Ours\n(BGE)"}
GEN_NAMES = {"direct": "Direct prompt", "naive_rag": "Naive RAG", "time_aware": "Time-aware (ours)",
             "tarag_official": "Official TARAG"}
T_ALL = "Generation, F1@10 (pesticide + dosage)"
T_DIR = "Direct prompt vs Naive RAG, F1@10"
T_ALL_P = "PASSED-ONLY: " + T_ALL
T_DIR_P = "PASSED-ONLY: " + T_DIR


def tex(s):
    return str(s).replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_") \
        .replace("#", "\\#")


def f3(v):
    return "--" if v is None else f"{v:.3f}"


def ci(g, bold=False):
    if not g:
        return "baseline"
    body = f"{g[0]:+.3f}\\ [{g[1]:+.3f},\\ {g[2]:+.3f}]"
    return f"$\\mathbf{{{body}}}$" if bold else f"${body}$"


def sig(g):
    """CI excludes 0 -> bold (shown as significant)."""
    return bool(g) and (g[1] > 0 or g[2] < 0)


# ------------------------------------------------------------------ figures
def fig_retrieval(r):
    s, v1 = "test2000", r.get("v1_reference_test2000", {})
    names = list(r[s])
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.2), sharey=True)
    for ax, metric in zip(axes, ("R@1", "R@10")):
        vals = [r[s][n]["v2"][metric] for n in names]
        gaps = []
        for v, n in zip(vals, names):
            g = r[s][n].get("gap_vs_naive", {}).get(metric)
            gaps.append([v, v + g[1] - g[0], v + g[2] - g[0]] if g else None)
        F.bars(ax, [FIG_RET.get(n, n) for n in names], vals, [F.colour(n) for n in names], gaps,
               [v1.get(n, {}).get(metric) for n in names], ylabel=metric if ax is axes[0] else "")
        ax.set_title(metric, fontsize=9)
        ax.tick_params(axis="x", labelsize=7)
        plt.setp(ax.get_xticklabels(), rotation=0, ha="center")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle(f"Retrieval on TAQA test ({r.get('n_test2000', 2000)} questions), v2 English", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig_retrieval_v2.pdf")
    plt.close(fig)


def gen_rows(res, t_rag, t_dir):
    """Per model: Direct (from the 40-id table) + the 3 RAG methods (80-id table)."""
    rag = {(x["model"], x["method"]): x for x in res["tables"].get(t_rag, {}).get("rows", [])}
    dr = {(x["model"], x["method"]): x for x in res["tables"].get(t_dir, {}).get("rows", [])}
    out = {}
    for m in MODELS:
        rows = []
        if (m, "direct") in dr:
            rows.append(dr[(m, "direct")])
        rows += [rag[(m, me)] for me in ("naive_rag", "time_aware", "tarag_official") if (m, me) in rag]
        if rows:
            out[m] = rows
    return out


def fig_generation(res, t_rag, t_dir, fname, note):
    rows_by = gen_rows(res, t_rag, t_dir)
    if not rows_by:
        return False
    fig, axes = plt.subplots(1, len(rows_by), figsize=(2.4 * len(rows_by) + 0.6, 3.1), sharey=True)
    axes = list(axes) if len(rows_by) > 1 else [axes]
    for ax, (m, rows) in zip(axes, rows_by.items()):
        vals = [x["F1"] for x in rows]
        gaps = [[x["F1"], x["F1"] + x["gap_vs_naive"][1] - x["gap_vs_naive"][0],
                 x["F1"] + x["gap_vs_naive"][2] - x["gap_vs_naive"][0]] if x["gap_vs_naive"] else None for x in rows]
        labels = [F.SHORT[x["method"]] + (f" ({x['n']} q)" if x["method"] == "direct" else "") for x in rows]
        F.bars(ax, labels, vals, [F.colour(x["method"]) for x in rows], gaps,
               [x.get("v1_reference") for x in rows], [x.get("paper_table4") for x in rows],
               "F1@10" if ax is axes[0] else "")
        ax.set_title(m.replace("deepseek-r1:", "DeepSeek-R1 "), fontsize=9)
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    n = res["tables"][t_rag]["questions"]
    fig.suptitle(f"English generation F1@10, v2 ({n} questions with RAG{note})", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / fname)
    plt.close(fig)
    return True


# ------------------------------------------------------------------ LaTeX
def tab_retrieval(r, key, title, label, v1key):
    rows, v1 = r.get(key, {}), r.get(v1key, {})
    if not rows:
        return []
    n = r.get("passed_only_counts", {}).get(key.replace("_passed_only", "")) if "passed" in key else \
        (2000 if key == "test2000" else 160)
    has_nd = any(x["v2"].get("nDCG@20") is not None for x in rows.values())
    out = ["\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
           f"\\caption{{{title} ({n} questions). Gap = method minus Naive RAG, paired bootstrap 95\\% CI "
           "(2,000 resamples); bold = CI excludes 0. v1 = old English translation (reference, not re-run).}",
           f"\\label{{{label}}}",
           "\\begin{tabular}{l" + "c" * (4 if has_nd else 3) + "c" + ("cc" if v1 else "") + "}", "\\toprule",
           "Method & R@1 & R@10 & MRR" + (" & nDCG@20" if has_nd else "") + " & $\\Delta$R@1 vs Naive [95\\% CI]"
           + (" & v1 R@1 & v1 R@10" if v1 else "") + " \\\\", "\\midrule"]
    for name, x in rows.items():
        m, g = x["v2"], x.get("gap_vs_naive", {}).get("R@1")
        gap = ci(g, sig(g))
        line = f"{tex(RET_NAMES.get(name, name))} & {f3(m['R@1'])} & {f3(m['R@10'])} & {f3(m['MRR'])}"
        if has_nd:
            line += f" & {f3(m.get('nDCG@20'))}"
        line += f" & {gap}"
        if v1:
            ref = v1.get(name)
            mark = "$^\\dagger$" if ref and ref.get("note") else ""
            line += f" & {f3(ref['R@1']) if ref else '--'}{mark} & {f3(ref['R@10']) if ref else '--'}{mark}"
        out.append(line + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    if any(v.get("note") for v in v1.values()):
        out.append("\\\\[2pt]{\\footnotesize $^\\dagger$ lab lists; the official re-rank has many tied scores, "
                   "so its order depends on the machine (tie noise possible).}")
    return out + ["\\end{table}", ""]


def tab_generation(res, t_rag, t_dir, title, label):
    rows_by = gen_rows(res, t_rag, t_dir)
    if not rows_by:
        return []
    n_rag = res["tables"][t_rag]["questions"]
    n_dir = res["tables"].get(t_dir, {}).get("questions", 0)
    out = ["\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
           f"\\caption{{{title}: F1@10 of pesticide + dosage (eval/f1\\_pesticide.py), DeepSeek-R1, top-10 records. "
           f"RAG methods on {n_rag} questions, Direct prompt on {n_dir} questions (gap vs Naive RAG on the same "
           "questions). Gap = paired bootstrap 95\\% CI (2,000 resamples); bold = CI excludes 0. v1 = old English "
           "translation (reference, not re-run); Paper = TARAG Table 4 (different hardware and matcher).}",
           f"\\label{{{label}}}", "\\begin{tabular}{llcccc}", "\\toprule",
           "Model & Method & F1@10 & $\\Delta$ vs Naive RAG [95\\% CI] & v1 & Paper \\\\", "\\midrule"]
    for k, (m, rows) in enumerate(rows_by.items()):
        if k:
            out.append("\\midrule")
        for x in rows:
            gap = ci(x["gap_vs_naive"], sig(x["gap_vs_naive"]))
            v1 = f3(x.get("v1_reference")) + ("$^\\dagger$" if x["method"] == "tarag_official"
                                               and x.get("v1_reference") is not None else "")
            meth = GEN_NAMES[x["method"]] + (f" ({n_dir} q)" if x["method"] == "direct" else "")
            out.append(f"{m.split(':')[1].upper()} & {tex(meth)} & {f3(x['F1'])} & {gap} & {v1} & "
                       f"{f3(x.get('paper_table4'))} \\\\")
    out += ["\\bottomrule", "\\end{tabular}",
            "\\\\[2pt]{\\footnotesize $^\\dagger$ lab lists, tie noise possible. Paper values converted from \\% "
            "to 0--1.}", "\\end{table}", ""]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rf, gf = RES_V2 / "retrieval_v2.json", RES_V2 / "v2_results.json"
    if not rf.exists():
        sys.exit("results_v2/retrieval_v2.json is missing (run V2_4_rebuild_and_eval_retrieval.bat first).")
    r = read_json(rf)
    res = read_json(gf) if gf.exists() else {"tables": {}}
    fig_retrieval(r)
    made_gen = fig_generation(res, T_ALL, T_DIR, "fig_gen_english_v2.pdf", "")
    made_p = fig_generation(res, T_ALL_P, T_DIR_P, "fig_gen_english_v2_passed_only.pdf", ", translation passed checks")

    tx = ["% v2 English tables, made by v2/s6_report_v2.py on " + time.strftime("%Y-%m-%d %H:%M"),
          "% Needs in the preamble:  \\usepackage{booktabs}", ""]
    tx += tab_retrieval(r, "test2000", "Retrieval on TAQA test, v2 English", "tab:retrieval_v2",
                        "v1_reference_test2000")
    tx += tab_generation(res, T_ALL, T_DIR, "English generation, v2", "tab:gen_english_v2")
    tx += ["% ---- optional extra tables (appendix) ----", ""]
    tx += tab_retrieval(r, "lab160", "Retrieval on the 160 lab questions incl. official TARAG (top-10 only), v2 English",
                        "tab:retrieval_lab160_v2", "v1_reference_lab160")
    tx += tab_retrieval(r, "test2000_passed_only", "Retrieval on TAQA test, v2, translation passed all checks",
                        "tab:retrieval_v2_passed", "none")
    tx += tab_generation(res, T_ALL_P, T_DIR_P, "English generation, v2, translation passed all checks",
                         "tab:gen_english_v2_passed")
    (OUT / "tables_v2.tex").write_text("\n".join(tx) + "\n", encoding="utf-8")

    n_ans = res.get("answers_found", 0)
    n_rag = res["tables"].get(T_ALL, {}).get("questions", 0)
    n_dir = res["tables"].get(T_DIR, {}).get("questions", 0)
    readme = f"""v2 REPORT FILES  (made {time.strftime('%Y-%m-%d %H:%M')} by FINAL_V2.bat -> v2/s6_report_v2.py)
==========================================================================================
v2 = the new consistent English translation of TAQA (made from the Chinese, one English name per pest and
pesticide). Answers found: {n_ans} of 840.

WHICH FILE REPLACES WHAT IN THE REPORT (Overleaf)
1. fig_retrieval_v2.pdf
   REPLACES the English retrieval figure (Recall@1 / Recall@10 of Naive RAG, BM25, hybrid, time-aware on TAQA test 2000).
   Upload it to Overleaf and change the file name in \\includegraphics{{...}} to fig_retrieval_v2.pdf.
2. fig_gen_english_v2.pdf
   REPLACES the English generation figure (F1@10 per DeepSeek-R1 size: Direct, Naive RAG, Time-aware, Official TARAG).
   Black diamonds = paper Table 4, black x = old v1 English numbers.
3. tables_v2.tex, table "tab:retrieval_v2"
   REPLACES the English retrieval table on test 2000.
4. tables_v2.tex, table "tab:gen_english_v2"
   REPLACES the English generation table (F1@10, with the paper Table 4 column).
5. Optional (appendix): tab:retrieval_lab160_v2 (160 lab questions incl. official TARAG), tab:retrieval_v2_passed and
   tab:gen_english_v2_passed (only items whose translation passed every automatic check),
   fig_gen_english_v2_passed_only.pdf.
The Chinese and Bangla tables/figures are NOT replaced (they do not use the English translation).

HOW TO PASTE
- In Overleaf: upload the 2 PDFs (Upload button, top left). Open tables_v2.tex here in Notepad, copy one whole block
  from \\begin{{table}} to \\end{{table}} and paste it over the old table. Add \\usepackage{{booktabs}} to the preamble
  once (near the other \\usepackage lines) if it is not there.
- Numbers are on a 0-1 scale (0.512 = 51.2%). Bold gap = the 95% CI does not include 0.

SENTENCES TO KEEP IN THE TEXT (caveats)
- v1 numbers are copied from the old result files, not re-run. Official TARAG v1 = lab lists; its re-rank has many
  tied scores, so its order depends on the machine (tie noise possible).
- All pest and pesticide English names in v2 were made by LLMs (Qwen2.5-14B-Instruct-AWQ, Groq gpt-oss-120b, Gemini)
  and were not checked by an expert.
- Translation check: {r.get('passed_only_counts', {}).get('test2000', '?')} of 2000 test questions passed all automatic
  checks (question and gold record). 6 of 2630 questions came back empty from Kaggle and were translated again with
  the same prompt by Groq gpt-oss-120b; they are flagged as failed and left out of the passed-only numbers.
- Paper Table 4 values were copied from the presentation slide; the paper's setup (hardware, matcher) differs.
- Generation is scored on {n_rag} of 80 questions (Direct on {n_dir} of 40). A question is left out only when the
  unchanged matcher (eval/f1_pesticide.py) finds no pesticide + dose in its v2 gold record. On 14 Dec this was T0555:
  in its gold record (2236_1) the translator merged the list numbers into the percentages ("75%" became "175 g/L"),
  so no "%" is left; the record is flagged v2_check_failed and was kept as it is (never replaced by v1 text).
Full numbers: results_v2/v2_results.md and results_v2/retrieval_v2.md.
"""
    (OUT / "README_REPORT_V2.txt").write_text(readme, encoding="utf-8")
    print("Report files in", OUT, ":", sorted(p.name for p in OUT.iterdir()))
    if not made_gen:
        print("NOTE: no generation answers yet, so fig_gen_english_v2.pdf and the generation table were not made.")


if __name__ == "__main__":
    main()
