"""v2 step 1b: one English name for every Chinese pesticide name in the records (pesticide glossary).

Why: in the first Kaggle smoke test the translator turned 敌敌畏 (dichlorvos) into "diazinon" and 杀虫双
(thiosultap) into "methomyl". No automatic check can see that, and wrong pesticides directly change F1.
So every pesticide name is translated by TWO independent models: Groq openai/gpt-oss-120b (temperature 0, reasoning
"medium", 25 names per request) and Google Gemini (temperature 0, key GEMINI_API_KEY in .env). Only names where both
give the same active ingredient(s) are "agreed"; only agreed names are given to the translator as required names.
The rest are left to the translator (as for any other word). A first single-model run (low reasoning, 60 per batch)
gave clear errors (辛硫磷 -> chlorpyrifos instead of phoxim), which is why two sources are required.
Names are found in docs.zh.json as "<strength>% <name> <formulation>" (e.g. 80%敌敌畏乳油).
Trade names are mapped to the ISO common name of their active ingredient(s) when known.

Output: data/v2/pesticide_glossary.json {zh: {en, agreed, en_groq, en_gemini, kind, mentions}}
        data/v2/pesticide_cache_groq.json, data/v2/pesticide_cache_gemini.json (resume), data/v2/logs/pesticide_log.jsonl
Run:  python v2/s1b_make_pesticide_glossary.py      (exit code 2 = daily limit, run again later)
"""
import collections
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v2 import CJK, DATA_V2, RES_V2, ROOT, DailyLimit, groq_chat, groq_client, json_from, read_json, write_json

GROQ_MODEL = "openai/gpt-oss-120b"
GEMINI_MODELS = ["gemini-3.5-flash", "gemini-3-flash-preview", "gemini-flash-latest", "gemini-3.1-pro-preview",
                 "gemini-pro-latest"]
GEMINI_PRO_MODELS = ["gemini-3.1-pro-preview", "gemini-pro-latest"]
BATCH = {"groq": 25, "gemini": 20, "gemini_pro": 20}
OUT = DATA_V2 / "pesticide_glossary.json"
CACHES = {"groq": DATA_V2 / "pesticide_cache_groq.json", "gemini": DATA_V2 / "pesticide_cache_gemini.json",
          "gemini_pro": DATA_V2 / "pesticide_cache_gemini_pro.json"}
LOG = DATA_V2 / "logs" / "pesticide_log.jsonl"
FORMS = ("可分散油悬浮剂|微囊悬浮剂|悬浮种衣剂|可湿性粉剂|可溶性粉剂|水分散粒剂|水溶性粒剂|可溶粉剂|可溶液剂|种衣剂|悬浮剂|"
         "胶悬剂|悬乳剂|微乳剂|水乳剂|浓乳剂|乳油|乳剂|油剂|水剂|颗粒剂|粒剂|烟剂|粉尘剂|粉剂|片剂|熏蒸剂|"
         "AS|EC|WP|SC|WG|WDG|SL|SP|ME|EW|GR|OD|FS|DP")
ITEM = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*([一-鿿·・A-Za-z0-9\-]{1,16}?)\s*(?:" + FORMS + ")")
LEAD = re.compile(r"^(?:的|用|喷|或|及|和|与|再|可用|选用|喷洒|喷施)+")
NOT_NAMES = {"可湿性", "可溶性", "水分散", "悬浮", "可溶"}

SYSTEM = """You translate Chinese pesticide names (as written in Chinese crop-protection advice) into English.
Input: a JSON list of {"id", "zh"}.
For EVERY item return {"id", "en", "kind"}:
- en: the ISO / standard English common name of the active ingredient, lower case (多菌灵 -> "carbendazim",
  敌敌畏 -> "dichlorvos", 杀虫双 -> "thiosultap-disodium", 甲基托布津 -> "thiophanate-methyl", 百菌清 -> "chlorothalonil",
  辛硫磷 -> "phoxim", 腐霉利 -> "procymidone"). Many Chinese names that look like trade names are in fact the official
  Chinese common names of an active ingredient: think carefully before answering "unknown".
  Mixtures written with · or 锰锌 etc.: join the active ingredients with " + " (甲霜·锰锌 -> "metalaxyl + mancozeb").
  Trade names: give the common name(s) of the active ingredient(s) (扑海因 -> "iprodione", 加瑞农 -> "kasugamycin + copper oxychloride").
  If you do not know the active ingredient of a trade name, write the name in pinyin with a capital letter (e.g. "Kejunzhuang").
  Obvious misspellings in the Chinese (吡虫琳 = 吡虫啉) get the correct name. Strip leftover words that are not part of the name.
  Never use Chinese characters.
- kind: "common_name", "mixture", "trade_name" or "unknown".
Output ONLY the JSON list."""


def extract():
    c = collections.Counter()
    for d in read_json(ROOT / "data" / "raw" / "docs.zh.json"):
        for m in ITEM.finditer(unicodedata.normalize("NFKC", d["answer"])):
            n = LEAD.sub("", m.group(2)).strip("·・-")
            if len(n) >= 2 and n not in NOT_NAMES and CJK.search(n):
                c[n] += 1
    return c


def gemini_call(cl, model, user):
    r = cl.chat.completions.create(model=model, temperature=0.0, max_tokens=16000,
                                   messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])
    return r.choices[0].message.content or ""


def fill(source, names, cache, groq_models=(GROQ_MODEL,)):
    """Translates the names missing in cache with one source. Returns True when complete."""
    import os
    if source == "groq":
        cl, models = groq_client(), list(groq_models)
    else:
        key = os.getenv("GEMINI_API_KEY", "")
        if not key:
            print("No GEMINI_API_KEY in .env: cannot make the second opinion.")
            return False
        from openai import OpenAI
        cl = OpenAI(api_key=key, base_url="https://generativelanguage.googleapis.com/v1beta/openai/", max_retries=0, timeout=300)
        models = list(GEMINI_PRO_MODELS if source == "gemini_pro" else GEMINI_MODELS)
    fails, waits, t0 = 0, 0, time.time()
    while models and fails < 5:
        todo = [n for n in names if n not in cache]
        if not todo:
            return True
        batch = todo[:BATCH[source]]
        user = json.dumps([{"id": j, "zh": n} for j, n in enumerate(batch)], ensure_ascii=False)
        try:
            if source == "groq":
                reply = groq_chat(cl, models[0], [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                                  max_tokens=8000, reasoning="medium")
            else:
                reply = gemini_call(cl, models[0], user)
        except DailyLimit:
            print(f"  {models[0]}: daily limit reached.", flush=True)
            models.pop(0)
            continue
        except Exception as e:                       # Gemini: model missing / quota / rate limit
            low = str(e).lower()
            if "429" in low and "per day" not in low and "quota" not in low and waits < 3:
                waits += 1
                print(f"  {models[0]}: rate limit, waiting 60s ({waits}/3)", flush=True); time.sleep(60); continue
            waits = 0
            print(f"  {models[0]}: not usable now ({low[:80]}), next model", flush=True)
            models.pop(0)
            continue
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"source": source, "model": models[0], "user": user, "reply": reply}, ensure_ascii=False) + "\n")
        got = 0
        rows = json_from(reply)
        if not isinstance(rows, list):          # reply cut off: keep every complete {...} item
            rows = []
            for m in re.finditer(r"\{[^{}]*\}", re.split(r"</think>", reply or "")[-1]):
                try:
                    rows.append(json.loads(m.group(0)))
                except json.JSONDecodeError:
                    pass
        for r in rows:
            if isinstance(r, dict) and isinstance(r.get("id"), int) and 0 <= r["id"] < len(batch):
                en = re.sub(r"\s+", " ", str(r.get("en", ""))).strip()
                if en and not CJK.search(en) and len(en) < 120:
                    cache[batch[r["id"]]] = {"en": en, "kind": str(r.get("kind", "")), "model": models[0]}
                    got += 1
        write_json(CACHES[source], cache)
        fails = 0 if got else fails + 1
        waits = 0
        print(f"  {source} {models[0] if models else '-'}: {sum(n in cache for n in names)}/{len(names)} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    return all(n in cache for n in names)


def norm(en):
    parts = [re.sub(r"[^a-z0-9]", "", p.lower()) for p in re.split(r"\s*\+\s*", en)]
    return "+".join(sorted(p for p in parts if p))


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    counts = extract()
    names = sorted(counts, key=lambda n: -counts[n])
    caches = {s: (read_json(CACHES[s]) if CACHES[s].exists() else {}) for s in CACHES}
    print(f"pesticide names: {len(names)}", flush=True)
    # stand-ins copied from the first (low-reasoning) run are asked again with the better settings
    caches["groq"] = {n: v for n, v in caches["groq"].items() if "first run" not in v.get("model", "")}
    ok_groq = fill("groq", names, caches["groq"])
    if not ok_groq:      # Groq daily limit: use the complete first gpt-oss-120b run (low reasoning) for the rest.
        old = DATA_V2 / "pesticide_cache.json"             # A weaker first source only lowers the number of
        if old.exists():                                   # agreed names; a name is forced only if Gemini agrees.
            for n, v in read_json(old).items():
                if n in names and n not in caches["groq"]:
                    caches["groq"][n] = {**v, "model": v.get("model", "") + " (first run, low reasoning)"}
            write_json(CACHES["groq"], caches["groq"])
        left = [n for n in names if n not in caches["groq"]]
        print(f"Groq side: {len(left)} names still missing, trying openai/gpt-oss-20b for them", flush=True)
        ok_groq = fill("groq", names, caches["groq"], groq_models=("openai/gpt-oss-20b",))
    ok = fill("gemini", names, caches["gemini"]) and ok_groq
    if not ok:
        print("Not finished (daily limit or broken replies). Progress saved; run again later.")
        return 2
    # third opinion (Gemini Pro, asked without seeing the other answers) only where Groq and Gemini Flash differ
    differ = [n for n in names if norm(caches["groq"][n]["en"]) != norm(caches["gemini"][n]["en"])]
    print(f"Groq and Gemini Flash differ on {len(differ)} names: asking Gemini Pro for those", flush=True)
    fill("gemini_pro", differ, caches["gemini_pro"])
    gl = {}
    for n in names:
        votes = {"groq": caches["groq"][n], "gemini": caches["gemini"][n]}
        if n in caches["gemini_pro"]:
            votes["gemini_pro"] = caches["gemini_pro"][n]
        agreed, en, by = False, "", []
        for x, y in (("groq", "gemini"), ("groq", "gemini_pro"), ("gemini", "gemini_pro")):
            if x in votes and y in votes and norm(votes[x]["en"]) == norm(votes[y]["en"]):
                pinyin = votes[x]["kind"] == votes[y]["kind"] == "unknown"
                if not pinyin:
                    agreed, en, by = True, votes[y]["en"], [x, y]
                    break
        gl[n] = {"en": en, "agreed": agreed, "agreed_by": by, "en_groq": votes["groq"]["en"],
                 "en_gemini": votes["gemini"]["en"], "en_gemini_pro": votes.get("gemini_pro", {}).get("en"),
                 "kind": votes["gemini"]["kind"], "mentions": counts[n]}
    write_json(OUT, gl)
    print("Groq side models:", dict(collections.Counter(caches["groq"][n]["model"] for n in names)))
    n_ag = sum(g["agreed"] for g in gl.values())
    m_ag = sum(g["mentions"] for g in gl.values() if g["agreed"])
    st = read_json(RES_V2 / "glossary_stats.json") if (RES_V2 / "glossary_stats.json").exists() else {}
    st["pesticide_glossary"] = {"names": len(gl), "agreed_names": n_ag, "mentions": sum(counts.values()),
                                "agreed_by": dict(collections.Counter("+".join(g["agreed_by"]) for g in gl.values() if g["agreed"])),
                                "agreed_mentions": m_ag, "gemini_models": dict(collections.Counter(
                                    caches["gemini"][n]["model"] for n in names))}
    write_json(RES_V2 / "glossary_stats.json", st)
    print(f"Saved {OUT}: {len(gl)} names, both sources agree on {n_ag} names = {m_ag}/{sum(counts.values())} mentions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
