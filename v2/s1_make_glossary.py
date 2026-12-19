"""v2 step 1: one English name for every Chinese pest/disease name in the records (the glossary).

Each unique Chinese name (docs.zh.json "disease") is translated ONCE with Groq openai/gpt-oss-120b
(temperature 0, 60 names per request). When 120b hits its daily limit, openai/gpt-oss-20b takes over.
When both are used up, progress is saved and the script stops with exit code 2 (run it again later;
V2_2_make_glossary.bat does this by itself). Free Groq limits: 1000 requests/day, 8000 tokens/min,
200,000 tokens/day per model.

Output: data/v2/pest_glossary.json  {zh_name: {en, scientific, v1_en_names_seen, records, model}}
        results_v2/glossary_stats.json (how many records' v1 English name differs from the glossary name)
        data/v2/glossary_cache.json (resume file), data/v2/logs/glossary_log.jsonl (every prompt and reply)
Run:  python v2/s1_make_glossary.py          (all names)
      python v2/s1_make_glossary.py 40       (smoke test: first 40 names only, glossary file not written)
"""
import collections
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v2 import (DATA_V2, GLOSSARY, RES_V2, ROOT, CJK, DailyLimit, groq_chat, groq_client, json_from,
                       read_json, write_json)

MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
BATCH = 60
CACHE = DATA_V2 / "glossary_cache.json"
LOG = DATA_V2 / "logs" / "glossary_log.jsonl"

SYSTEM = """You translate Chinese names of crop pests and crop diseases into English, for a plant-protection database.
Input: a JSON list of {"id", "zh", "old"}: zh = the Chinese name, old = an old machine translation (often wrong or too literal; use it only as a hint).
For EVERY item return {"id", "en", "scientific"}:
- en: the common English name used in English plant-protection literature (CABI, EPPO, extension services).
  Keep the crop when the Chinese name contains it: 香蕉冠腐病 -> "banana crown rot", 苹果腐烂病 -> "apple Valsa canker".
  For insects and mites use the standard common name (斜纹夜蛾 -> "common cutworm", 二化螟 -> "striped rice stem borer").
  If no common English name exists, write a clear descriptive name (crop + organism type + symptom), never pinyin.
  Lower case except proper nouns and genus names. No Chinese characters. No brackets.
- scientific: the scientific (Latin) name of the pest or pathogen if you know it with confidence, else "".
Output ONLY the JSON list, nothing else."""


def log(model, user, reply):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": model, "user": user,
                            "reply": reply}, ensure_ascii=False) + "\n")


def good(row):
    en = str(row.get("en", "")).strip()
    return bool(en) and not CJK.search(en) and len(en) < 120


def main(limit=None):
    zh = read_json(ROOT / "data" / "raw" / "docs.zh.json")
    en = read_json(ROOT / "data" / "raw" / "docs.en.json")
    assert [a["doc"] for a in zh] == [b["doc"] for b in en], "docs.zh and docs.en do not line up"
    seen = collections.defaultdict(collections.Counter)
    for a, b in zip(zh, en):
        seen[a["disease"].strip()][b["disease"].strip()] += 1
    names = [n for n in seen if n]
    if limit:
        names = names[:limit]
    cache = read_json(CACHE) if CACHE.exists() else {}
    todo = [n for n in names if n not in cache]
    print(f"Chinese names: {len(names)} | already done: {len(names) - len(todo)} | to do: {len(todo)}", flush=True)

    cl = groq_client()
    models = list(MODELS)
    t0 = time.time()
    fails = 0
    while models and fails < 5:
        todo = [n for n in names if n not in cache]
        if not todo:
            break
        batch = todo[:BATCH]
        payload = [{"id": j, "zh": n, "old": seen[n].most_common(1)[0][0]} for j, n in enumerate(batch)]
        user = json.dumps(payload, ensure_ascii=False)
        try:
            reply = groq_chat(cl, models[0], [{"role": "system", "content": SYSTEM},
                                              {"role": "user", "content": user}], max_tokens=6000)
        except DailyLimit:
            print(f"  {models[0]}: daily limit reached.", flush=True)
            models.pop(0)
            continue
        log(models[0], user, reply)
        rows = json_from(reply) or []
        got = 0
        for r in rows:
            if isinstance(r, dict) and isinstance(r.get("id"), int) and 0 <= r["id"] < len(batch) and good(r):
                cache[batch[r["id"]]] = {"en": re.sub(r"\s+", " ", str(r["en"])).strip(),
                                         "scientific": str(r.get("scientific") or "").strip(),
                                         "model": models[0]}
                got += 1
        write_json(CACHE, cache)
        if got == 0:                            # missing items are simply asked again next round
            fails += 1
            print("  empty or broken reply, trying the batch again", flush=True)
            time.sleep(10)
        else:
            fails = 0
        done = len([n for n in names if n in cache])
        print(f"  {models[0] if models else '-'}: {done}/{len(names)} names  ({(time.time() - t0) / 60:.1f} min)", flush=True)

    missing = [n for n in names if n not in cache]
    if missing:
        print(f"Not finished: {len(missing)} names left (daily limit or broken replies). "
              "Progress is saved; run again later.", flush=True)
        return 2
    if limit:
        print("Smoke test OK. Example:", json.dumps({n: cache[n] for n in names[:5]}, ensure_ascii=False, indent=1))
        return 0

    # -------- final glossary + stats --------
    counts = collections.Counter(a["disease"].strip() for a in zh)
    glossary = {n: {"en": cache[n]["en"], "scientific": cache[n]["scientific"],
                    "v1_en_names_seen": sorted(seen[n]), "records": counts[n], "model": cache[n]["model"]}
                for n in names}
    write_json(GLOSSARY, glossary)
    norm = lambda s: re.sub(r"\s+", " ", s.strip().lower())
    diff_rec = sum(1 for a, b in zip(zh, en) if a["disease"].strip() and
                   norm(b["disease"]) != norm(glossary[a["disease"].strip()]["en"]))
    by_en = collections.defaultdict(list)
    for n, g in glossary.items():
        by_en[norm(g["en"])].append(n)
    stats = {"unique_chinese_names": len(names),
             "records": len(zh),
             "records_with_name": sum(1 for a in zh if a["disease"].strip()),
             "records_v1_name_differs_from_glossary": diff_rec,
             "names_v1_differs_from_glossary": sum(1 for n in names if norm(seen[n].most_common(1)[0][0]) != norm(glossary[n]["en"])),
             "names_with_scientific_name": sum(1 for g in glossary.values() if g["scientific"]),
             "names_by_model": dict(collections.Counter(g["model"] for g in glossary.values())),
             "english_names_shared_by_2plus_chinese_names": {k: v for k, v in by_en.items() if len(v) > 1}}
    write_json(RES_V2 / "glossary_stats.json", stats)
    print(json.dumps({k: v for k, v in stats.items() if k != "english_names_shared_by_2plus_chinese_names"}, indent=1))
    print("English names shared by 2+ Chinese names:", len(stats["english_names_shared_by_2plus_chinese_names"]))
    print("Saved", GLOSSARY)
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else None))
