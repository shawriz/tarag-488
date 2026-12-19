# Adds the Kaggle answers into results/lab_generation_bangla_v2_home.jsonl (skips any already there).
import json, os, shutil, time
home = "results/lab_generation_bangla_v2_home.jsonl"
kag = "kaggle/bangla_v2_kaggle.jsonl"
if not os.path.exists(kag):
    raise SystemExit("Put the downloaded bangla_v2_kaggle.jsonl inside the kaggle folder first.")
def rows(path):
    out = []
    for line in open(path, encoding="utf-8-sig"):
        line = line.strip().lstrip("﻿")
        if line: out.append(json.loads(line))
    return out
have = {(o["model"], o["method"], o["id"]) for o in rows(home)} if os.path.exists(home) else set()
backup = home.replace(".jsonl", f"_before_kaggle_{time.strftime('%Y%m%d_%H%M')}.jsonl")
if os.path.exists(home): shutil.copy(home, backup); print("Backup:", backup)
added = 0
with open(home, "a", encoding="utf-8") as f:
    for o in rows(kag):
        k = (o["model"], o["method"], o["id"])
        if k not in have:
            f.write(json.dumps(o, ensure_ascii=False) + "\n"); have.add(k); added += 1
print("Added", added, "Kaggle answers.")
from collections import Counter
c = Counter((o["model"], o["method"]) for o in rows(home))
for k in sorted(c): print(f"  {k[0]:18} {k[1]:14} {c[k]}/60")
