"""v2 step 2c (PC): LLM-as-judge check of the translation on a random sample.

50 random records and 50 random questions (seed 0, drawn from ALL items, not "first N", because the files
are ordered by time category). Judge: Groq openai/gpt-oss-120b, temperature 0. For each item the judge sees
the Chinese original and one English translation and answers in JSON: meaning / pest / time / numbers correct.
The v2 translation AND the old v1 translation of the same items are judged the same way, for comparison.
Resumable (data/v2/judge_cache.json); stops cleanly at the daily limit (exit code 2).
Output: results_v2/translation_quality.json
Run:  python v2/s2c_judge_quality.py          (or: ... 5   for a 5+5 smoke test)
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v2 import (DATA_V2, DOCS_EN_V2, RES_V2, ROOT, DailyLimit, groq_chat, groq_client, json_from, read_json,
                       write_json)

MODEL = "openai/gpt-oss-120b"
CACHE = DATA_V2 / "judge_cache.json"
SYSTEM = """You are a strict bilingual (Chinese-English) reviewer of translations in crop protection.
You get a Chinese original and an English translation. Judge the translation only against the Chinese.
Answer ONLY with a JSON object:
{"meaning_ok": true/false,   // same meaning, nothing important added or lost
 "pest_ok": true/false,      // the pest/disease (and crop) is the same organism/disease as in the Chinese
 "time_ok": true/false,      // months, seasons and crop stages are the same (true if the Chinese has none)
 "numbers_ok": true/false,   // every number, %, dose and dilution is the same (true if there are none)
 "comment": "<max 25 words: what is wrong, or ''>"}"""


def main(n=50):
    sets = {"records": [], "questions": []}
    zh = read_json(ROOT / "data" / "raw" / "docs.zh.json")
    v1 = {d["doc"]: d for d in read_json(ROOT / "data" / "raw" / "docs.en.json")}
    v2 = {d["doc"]: d for d in read_json(DOCS_EN_V2)}
    rnd = random.Random(0)
    for d in rnd.sample(zh, n):
        z = f"病虫害: {d['disease']}\n时间: {d['time']}\n内容: {d['answer']}"
        for ver, src in (("v2", v2), ("v1", v1)):
            e = src[d["doc"]]
            sets["records"].append({"key": f"rec|{d['doc']}|{ver}", "item": d["doc"], "version": ver, "zh": z,
                                    "en": f"Pest/disease: {e['disease']}\nTime: {e['time']}\nText: {e['answer']}"})
    test = read_json(DATA_V2 / "test_2000_v2.json") + read_json(DATA_V2 / "dev_600_v2.json")
    for i, q in enumerate(rnd.sample(test, n)):
        for ver, txt in (("v2", q["query"]), ("v1", q["query_v1"])):
            sets["questions"].append({"key": f"q|{q['query_zh']}|{ver}", "item": q["query_zh"], "version": ver,
                                      "zh": q["query_zh"], "en": txt})
    cache = read_json(CACHE) if CACHE.exists() else {}
    cl = groq_client()
    todo = [x for s in sets.values() for x in s if x["key"] not in cache]
    print(f"items to judge: {len(todo)} (already done {sum(len(s) for s in sets.values()) - len(todo)})", flush=True)
    for k, x in enumerate(todo):
        try:
            reply = groq_chat(cl, MODEL, [{"role": "system", "content": SYSTEM},
                                          {"role": "user", "content": f"Chinese:\n{x['zh']}\n\nEnglish:\n{x['en']}"}],
                              max_tokens=2000)
        except DailyLimit:
            print("Daily Groq limit reached. Progress saved; run again tomorrow.")
            return 2
        o = json_from(reply, "obj")
        if isinstance(o, dict):
            cache[x["key"]] = o
            write_json(CACHE, cache)
        if k % 10 == 0:
            print(f"  judged {k + 1}/{len(todo)}", flush=True)

    out = {"judge": MODEL, "sample_per_kind": n, "seed": 0, "summary": {}, "items": {}}
    for kind, rows in sets.items():
        for ver in ("v2", "v1"):
            got = [cache[x["key"]] for x in rows if x["version"] == ver and x["key"] in cache]
            if not got:
                continue
            s = {f: round(sum(bool(g.get(f)) for g in got) / len(got), 3)
                 for f in ("meaning_ok", "pest_ok", "time_ok", "numbers_ok")}
            s["all_ok"] = round(sum(all(bool(g.get(f)) for f in ("meaning_ok", "pest_ok", "time_ok", "numbers_ok"))
                                    for g in got) / len(got), 3)
            s["judged"] = len(got)
            out["summary"][f"{kind} {ver}"] = s
        out["items"][kind] = [{**{k: x[k] for k in ("item", "version", "en")}, "judge": cache.get(x["key"])} for x in rows]
    write_json(RES_V2 / ("translation_quality.json" if n == 50 else f"translation_quality_smoke{n}.json"), out)
    print(json.dumps(out["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 50))
