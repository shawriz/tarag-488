"""v2 step 0: find the Chinese original of every question we evaluate on.

Our question sets (eval/test_2000.json, dev_600.json, lab_big_160.json, test_queries_30.json) were made by
eval/make_query_sets.py from data/raw/query_{1..4}.en.json. query_i.en and query_i.zh line up one-to-one by
position, so we repeat the same loop to get (file, position) of every question and take the Chinese text at
that position. Checks: same golden_answer and time_category in .en and .zh, and the 160 lab questions must
give exactly the Chinese text already in eval/lab_big_160_zh.json.

Downloads (once) query_1..4.zh.json from the dataset's GitHub repo (github.com/lee-hash1/agri_rag,
data/queries/, about 15 MB) into data/v2/zh_raw/. Nothing in data/raw/ is touched.
Output: data/v2/questions_zh.json  (source key -> Chinese question; this is the only question file sent to Kaggle)
        data/v2/question_map.json   (set -> list of {idx, id, src}; stays on the PC)
Run:  python v2/s0_get_chinese_questions.py
"""
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v2 import DATA_V2, QUESTIONS_ZH, QUESTION_MAP, ROOT, SETS, read_json, write_json

URL = "https://raw.githubusercontent.com/lee-hash1/agri_rag/main/data/queries/query_{i}.zh.json"
ZH_RAW = DATA_V2 / "zh_raw"


def download():
    ZH_RAW.mkdir(parents=True, exist_ok=True)
    for i in (1, 2, 3, 4):
        f = ZH_RAW / f"query_{i}.zh.json"
        if f.exists() and f.stat().st_size > 100000:
            continue
        print(f"Downloading query_{i}.zh.json ...", flush=True)
        tmp = f.with_suffix(".part")
        urllib.request.urlretrieve(URL.format(i=i), tmp)
        tmp.replace(f)


def main():
    download()
    raw = ROOT / "data" / "raw"
    dup = json.loads((ROOT / "data" / "processed" / "duplicate_map.json").read_text())
    src, en_rows, zh_rows = {}, {}, {}
    for i in (1, 2, 3, 4):
        en = read_json(raw / f"query_{i}.en.json")
        zh = read_json(ZH_RAW / f"query_{i}.zh.json")
        assert len(en) == len(zh), f"query_{i}: {len(en)} English vs {len(zh)} Chinese rows"
        for p, (a, b) in enumerate(zip(en, zh)):
            key = f"q{i}_{p}"
            en_rows[key], zh_rows[key] = a, b
            src.setdefault(a["query"].strip().lower(), key)       # first occurrence, as make_query_sets.py

    qmap, needed, problems = {}, {}, []
    for name, fname in SETS.items():
        items = read_json(ROOT / "eval" / fname)
        rows = []
        for idx, q in enumerate(items):
            key = src.get(q["query"].strip().lower())
            if key is None:
                problems.append(f"{name}[{idx}] has no source question"); continue
            a, b = en_rows[key], zh_rows[key]
            if a["golden_answer"] != b["golden_answer"] or a["time_category"] != b["time_category"]:
                problems.append(f"{name}[{idx}] en/zh rows do not line up ({key})")
            gold = q.get("gold") or q.get("relevant")
            if name != "hand30" and dup.get(a["golden_answer"], a["golden_answer"]) != gold[0]:
                problems.append(f"{name}[{idx}] gold differs from source row ({key})")
            rows.append({"idx": idx, "id": q.get("id", f"{name}_{idx}"), "src": key})
            needed[key] = {"query_zh": b["query"].strip(), "time_category": b["time_category"]}
        qmap[name] = rows

    lab_zh = read_json(ROOT / "eval" / "lab_big_160_zh.json")
    same = sum(needed[r["src"]]["query_zh"] == q["query_zh"].strip() for r, q in zip(qmap["lab_big_160"], lab_zh))
    print(f"lab 160: Chinese text equal to eval/lab_big_160_zh.json for {same}/160")
    if same != 160:
        problems.append(f"lab 160 Chinese text check: only {same}/160 equal")
    write_json(QUESTIONS_ZH, needed)
    write_json(QUESTION_MAP, qmap)
    for n, rows in qmap.items():
        print(f"{n:12s} {len(rows)} questions mapped")
    print("unique Chinese questions to translate:", len(needed))
    if problems:
        print("PROBLEMS:", len(problems)); print("\n".join(problems[:20]))
        sys.exit(1)
    print("All checks passed. Saved", QUESTIONS_ZH)


if __name__ == "__main__":
    main()
