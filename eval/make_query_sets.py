"""Makes the evaluation question sets from the TARAG benchmark questions (fixed seed, repeatable).

  dev_600.json      : 600 questions (150 per time category) used ONLY to tune time_aware weights
  test_2000.json    : 2,000 held-out questions (500 per category); no gold record shared with dev
  hand30_candidates : 30 questions (8/7/8/7) for hand labelling -> eval/test_queries_30.json

Run:  python eval/make_query_sets.py
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

random.seed(42)
dup = json.loads((C.PROCESSED / "duplicate_map.json").read_text())
qs, seen = [], set()
for f in C.QUERY_FILES:
    for q in json.loads(f.read_text(encoding="utf-8")):
        text = q["query"].strip()
        if text.lower() in seen:
            continue
        seen.add(text.lower())
        gold = dup.get(q["golden_answer"], q["golden_answer"])
        qs.append({"query": text, "gold": [gold], "time_category": q["time_category"],
                   "reference_answer": q["answer"]})

by_cat = {c: [q for q in qs if q["time_category"] == c] for c in (1, 2, 3, 4)}
for v in by_cat.values():
    random.shuffle(v)

# dev first, then test from questions whose gold record is not used in dev
dev = [q for c in (1, 2, 3, 4) for q in by_cat[c][:150]]
dev_gold = {q["gold"][0] for q in dev}
test, hand = [], []
for c, n_hand in zip((1, 2, 3, 4), (8, 7, 8, 7)):
    rest = [q for q in by_cat[c][150:] if q["gold"][0] not in dev_gold]
    test += rest[:500]
    used = {q["gold"][0] for q in test}
    pool = [q for q in rest[500:] if q["gold"][0] not in used]
    hand += pool[:n_hand]

out = Path(__file__).parent
(out / "dev_600.json").write_text(json.dumps(dev, indent=1, ensure_ascii=False))
(out / "test_2000.json").write_text(json.dumps(test, indent=1, ensure_ascii=False))
(out / "hand30_candidates.json").write_text(json.dumps(hand, indent=1, ensure_ascii=False))
print("unique questions:", len(qs), "| dev", len(dev), "| test", len(test), "| hand", len(hand))
