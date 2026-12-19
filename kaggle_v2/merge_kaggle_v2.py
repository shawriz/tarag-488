# Adds the Kaggle v2 answers into results_v2/lab_generation_v2.jsonl (skips any already there).
# A backup of the old file is made first. Same idea as kaggle/merge_kaggle.py (Bangla v2 run).
import glob, json, os, shutil, sys, time
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
home = os.path.join(ROOT, "results_v2", "lab_generation_v2.jsonl")
src = sorted(glob.glob(os.path.join(ROOT, "kaggle_v2", "from_kaggle", "lab_generation_v2_kaggle*.jsonl")))
if not src:
    raise SystemExit("Put the downloaded lab_generation_v2_kaggle.jsonl inside kaggle_v2\\from_kaggle first.")

def rows(path):
    out = []
    for line in open(path, encoding="utf-8-sig"):
        line = line.strip().lstrip("﻿")
        if line: out.append(json.loads(line))
    return out

os.makedirs(os.path.dirname(home), exist_ok=True)
have = {(o["model"], o["method"], o["id"]) for o in rows(home)} if os.path.exists(home) else set()
if os.path.exists(home):
    backup = home.replace(".jsonl", f"_before_merge_{time.strftime('%Y%m%d_%H%M')}.jsonl")
    shutil.copy(home, backup); print("Backup:", backup)
added = 0
with open(home, "a", encoding="utf-8") as f:
    for s in src:
        for o in rows(s):
            k = (o["model"], o["method"], o["id"])
            if k not in have:          # empty answers are kept, as in v1 (they count as F1 = 0)
                f.write(json.dumps(o, ensure_ascii=False) + "\n"); have.add(k); added += 1
print("Added", added, "Kaggle answers.")
want = {"naive_rag": 80, "time_aware": 80, "tarag_official": 80, "direct": 40}
c = Counter((o["model"], o["method"]) for o in rows(home))
total = 0
for m in ["deepseek-r1:14b", "deepseek-r1:7b", "deepseek-r1:1.5b"]:
    for me, n in want.items():
        print(f"  {m:18} {me:20} {c.get((m, me), 0)}/{n}"); total += c.get((m, me), 0)
print(f"Total {total}/840")
