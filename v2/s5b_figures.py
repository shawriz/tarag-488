"""v2 step 5b (PC): one PDF figure per result (matplotlib, serif font, report colours).
Colours: Naive #7FA7D6, Ours (time-aware) #2E8B57, Official #E8945A, Direct #BDBDBD; BM25/hybrid grey.
Bars = v2. Black x = old v1 reference (from existing files, not re-run). Black diamond = paper Table 4.
Error bars = paired bootstrap 95% CI of the gap vs Naive RAG, drawn around the bar.
Output: results_v2/figures/*.pdf
Run:  python v2/s5b_figures.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v2 import RES_V2, read_json

import matplotlib                                    # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import numpy as np                                   # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
COL = {"naive": "#7FA7D6", "ours": "#2E8B57", "official": "#E8945A", "direct": "#BDBDBD", "other": "#8C8C8C"}
SHORT = {"direct": "Direct", "naive_rag": "Naive RAG", "time_aware": "Time-aware (ours)", "tarag_official": "Official TARAG"}
FIG = RES_V2 / "figures"


def colour(name):
    n = name.lower()
    if "official" in n:
        return COL["official"]
    if "time_aware" in n or "time-aware" in n:
        return COL["ours"]
    if "vector" in n or "naive" in n:
        return COL["naive"]
    if "direct" in n:
        return COL["direct"]
    return COL["other"]


def bars(ax, labels, vals, colours, gaps=None, v1=None, paper=None, ylabel="", ref=None):
    x = np.arange(len(labels))
    ax.bar(x, vals, 0.62, color=colours, edgecolor="black", linewidth=0.4, label="v2")
    for i, g in enumerate(gaps or []):
        if g:
            ax.errorbar(x[i], vals[i], yerr=[[g[0] - g[1]], [g[2] - g[0]]], color="black", capsize=2, linewidth=0.7)
    if v1 and any(v is not None for v in v1):
        ax.scatter([xi for xi, v in zip(x, v1) if v is not None], [v for v in v1 if v is not None], marker="x",
                   color="black", s=22, zorder=3, label="v1 reference")
    if paper and any(v is not None for v in paper):
        ax.scatter([xi for xi, v in zip(x, paper) if v is not None], [v for v in paper if v is not None], marker="D",
                   color="black", s=14, zorder=3, label="paper Table 4")
    if ref:
        ax.axhline(ref[0], color="black", linestyle="--", linewidth=0.7)
        ax.text(len(labels) - 0.5, ref[0], ref[1], ha="right", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1)


def retrieval():
    f = RES_V2 / "retrieval_v2.json"
    if not f.exists():
        return
    r = read_json(f)
    for s, title, v1 in (("test2000", "v2 test 2000", r.get("v1_reference_test2000", {})),
                         ("lab160", "v2 lab 160", r.get("v1_reference_lab160", {}))):
        for metric in ("R@1", "R@10"):
            names = list(r[s])
            fig, ax = plt.subplots(figsize=(6.2, 3.0))
            ref = None
            zh = r.get("chinese_reference_lab160", {}).get("Chinese dense (BGE-M3)") if s == "lab160" else None
            if zh:
                ref = (zh[metric], "Chinese dense (old run)")
            vals = [r[s][n]["v2"][metric] for n in names]
            gaps = [(lambda g, v: [v, v + g[1] - g[0], v + g[2] - g[0]])(r[s][n]["gap_vs_naive"][metric], vals[i])
                    if r[s][n].get("gap_vs_naive", {}).get(metric) else None for i, n in enumerate(names)]
            bars(ax, names, vals, [colour(n) for n in names], gaps, [v1.get(n, {}).get(metric) for n in names],
                 ylabel=metric, ref=ref)
            ax.set_title(f"Retrieval {metric}, {title}")
            ax.legend(frameon=False, fontsize=7, loc="upper left")
            fig.tight_layout()
            fig.savefig(FIG / f"retrieval_{s}_{metric.replace('@', '')}_v2.pdf")
            plt.close(fig)


def generation():
    f = RES_V2 / "v2_results.json"
    if not f.exists():
        return
    r = read_json(f)
    zh = {row["model"]: row["F1@10"] for row in r.get("chinese_reference", {}).get("rows", []) if "Naive" in row["method"]}
    for title, t in r["tables"].items():
        if not t.get("rows"):
            continue
        models = list(dict.fromkeys(x["model"] for x in t["rows"]))
        fig, axes = plt.subplots(1, len(models), figsize=(2.3 * len(models) + 0.6, 3.0), sharey=True, squeeze=False)
        axes = list(axes[0])
        for ax, m in zip(axes, models):
            rows = [x for x in t["rows"] if x["model"] == m]
            vals = [x["F1"] for x in rows]
            gaps = [[x["F1"], x["F1"] + x["gap_vs_naive"][1] - x["gap_vs_naive"][0],
                     x["F1"] + x["gap_vs_naive"][2] - x["gap_vs_naive"][0]] if x["gap_vs_naive"] else None for x in rows]
            ref = (zh[m], "Chinese naive (old)") if (m in zh and "F1@10" in title and "Direct" not in title) else None
            bars(ax, [SHORT[x["method"]] for x in rows], vals, [colour(x["method"]) for x in rows], gaps,
                 [x.get("v1_reference") for x in rows], [x.get("paper_table4") for x in rows],
                 "F1" if ax is axes[0] else "", ref)
            ax.set_title(m.replace("deepseek-r1:", "DeepSeek-R1 "), fontsize=9)
        axes[0].legend(frameon=False, fontsize=7, loc="upper left")
        fig.suptitle(f"{title} ({t['questions']} questions)", fontsize=9)
        fig.tight_layout()
        name = "".join(ch if ch.isalnum() else "_" for ch in title.lower()).strip("_")
        fig.savefig(FIG / f"generation_{'_'.join(x for x in name.split('_') if x)}_v2.pdf")
        plt.close(fig)
    rows = [(f"{x['model'].split(':')[1]} {SHORT[x['method']]} | {'number-only' if 'number' in title else 'F1@10'}"
             f"{' (40 q)' if 'Direct' in title else ''}", x["gap_vs_naive"], x["method"])
            for title, t in r["tables"].items() for x in t.get("rows", []) if x["gap_vs_naive"]]
    if rows:
        fig, ax = plt.subplots(figsize=(6.2, 0.22 * len(rows) + 0.8))
        for k, (lab, g, me) in enumerate(rows):
            ax.errorbar(g[0], k, xerr=[[g[0] - g[1]], [g[2] - g[0]]], fmt="o", color=colour(me), ecolor="black",
                        markersize=4, capsize=2, linewidth=0.7)
        ax.axvline(0, color="black", linewidth=0.7)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([x[0] for x in rows], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("F1 minus Naive RAG F1 (same model, same questions), paired bootstrap 95% CI")
        ax.set_title("v2 generation: gap vs Naive RAG", fontsize=9)
        fig.tight_layout()
        fig.savefig(FIG / "generation_gaps_vs_naive_v2.pdf")
        plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    retrieval()
    generation()
    print("Figures:", sorted(p.name for p in FIG.glob("*.pdf")))


if __name__ == "__main__":
    main()
