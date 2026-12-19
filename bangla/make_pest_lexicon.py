"""Builds the Bangla pest/disease lexicon used by the chat page (Bangla search + autocomplete).

Three steps (all resumable; Groq + Gemini free tiers, every free model is one parallel worker; run again if limits stop it):
  1. names : for every pest/disease name in the knowledge base an LLM gives the Bangla name a Bangladeshi
             farmer would use (bn), a Bangla-script transliteration of the English name (bn_tr) and the crop (crop_en).
  2. crops : every distinct crop_en is translated ONCE (so "rice" is always ধান, never চাল).
  3. times : every distinct time/stage text (top 2 per pest) is translated ONCE. A translation is kept only if
             its month names match the English (e.g. June -> জুন); otherwise the page shows the English time.
The English name and times come from the records, never from the LLM.

Run:  .venv\\Scripts\\python bangla\\make_pest_lexicon.py
Output: data/processed/pest_lexicon.json  (+ cache files pest_lexicon_parts.json), prompts in bangla/logs/prompts_log.jsonl
Note for the report: the Bangla names are LLM-made and were NOT checked by an agronomist.
"""
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from pipeline.rag import client

OUT = C.PROCESSED / "pest_lexicon.json"
PARTS = C.PROCESSED / "pest_lexicon_parts.json"
LOGS = Path(__file__).parent / "logs"
# Every free model that answered a test call on 10 Dec 2026; each has its own free limit, so each is one worker.
# allam-2-7b is left out (answered "rice" in Russian). Models with no access / zero free quota drop out by themselves.
GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-safeguard-20b"]
GEMINI_MODELS = ["gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "gemini-3-flash-preview",
                 "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.1-flash-lite-preview", "gemini-flash-latest",
                 "gemini-flash-lite-latest", "gemini-3.1-pro-preview", "gemini-pro-latest", "gemini-4-carbon",
                 "gemini-4-hydrogen", "gemini-4-neon", "gemma-4-31b-it", "gemma-4-26b-a4b-it"]
GEMINI_KEY = os.getenv("GEMINI_API_KEY", "")
MODELS = GROQ_MODELS + (GEMINI_MODELS if GEMINI_KEY else [])
_clients = {}


def client_for(model):
    """Groq for Groq models, Google's OpenAI-compatible endpoint for Gemini / Gemma."""
    gem = model.startswith(("gemini", "gemma"))
    if gem not in _clients:
        from openai import OpenAI
        _clients[gem] = (OpenAI(api_key=GEMINI_KEY, base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                                max_retries=0, timeout=180) if gem else client())
    return _clients[gem]
LOCK = threading.Lock()

NAME_SYSTEM = """You help build a Bangla dictionary of crop pests and diseases for farmers in Bangladesh.
You get a JSON list of items with: id, name (English pest or disease name), hint (start of a record about it).
For EVERY item return {"id", "bn", "bn_tr", "crop_en"}:
- bn: the Bangla name a Bangladeshi farmer would use. If a common local name exists (as used by DAE / BRRI / BARI), use it, e.g. brown planthopper = বাদামি গাছফড়িং, rice bug = গান্ধি পোকা, rice stem borer = ধানের মাজরা পোকা, late blight of potato = আলুর নাবি ধসা রোগ. Otherwise write a clear Bangla translation (crop + kind of pest or disease). The rice plant / rice field is ধান, never চাল.
- bn_tr: the English name written in Bangla letters (transliteration), e.g. brown planthopper = ব্রাউন প্ল্যান্টহপার.
- crop_en: the main crop in English, lower case (e.g. "rice", "tea", "apple", "persimmon"). Use the name and the hint. "" if unclear.
Output ONLY a JSON list, nothing else."""

CROP_SYSTEM = """Translate each English crop or plant name into the Bangla word a Bangladeshi farmer uses for the crop/plant.
Rice (the plant, field or crop) = ধান, never চাল. Wheat = গম, maize/corn = ভুট্টা, potato = আলু, tea = চা, jute = পাট, mustard/rapeseed = সরিষা.
If no common Bangla word exists, write the English name in Bangla letters (e.g. persimmon = পার্সিমন).
Input: JSON list of {"id", "en"}. Output ONLY a JSON list of {"id", "bn"}."""

TIME_SYSTEM = """Translate each English time or crop-stage text into short, plain Bangla for a farmer.
Keep every month exactly (January=জানুয়ারি, February=ফেব্রুয়ারি, March=মার্চ, April=এপ্রিল, May=মে, June=জুন,
July=জুলাই, August=আগস্ট, September=সেপ্টেম্বর, October=অক্টোবর, November=নভেম্বর, December=ডিসেম্বর).
Rice = ধান. Keep numbers. Input: JSON list of {"id", "en"}. Output ONLY a JSON list of {"id", "bn"}."""

MONTHS = {"january": "জানুয়ারি", "february": "ফেব্রুয়ারি", "march": "মার্চ", "april": "এপ্রিল", "may": "মে",
          "june": "জুন", "july": "জুলাই", "august": "আগস্ট", "september": "সেপ্টেম্বর", "october": "অক্টোবর",
          "november": "নভেম্বর", "december": "ডিসেম্বর"}


def months_ok(en, bn):
    """True if the Bangla text names exactly the same months as the English text."""
    want = {MONTHS[w] for w in re.findall(r"[a-z]+", en.lower()) if w in MONTHS}
    have = set()
    for tok in re.findall(r"[\u0980-\u09FF]+", bn):
        for m in MONTHS.values():
            if tok.startswith(m) and tok[len(m):] in ("", "র", "ের", "ে", "তে", "েই", "য়", "এর"):
                have.add(m)
    return want == have


def log(step, model, system, user, reply):
    LOGS.mkdir(exist_ok=True)
    with open(LOGS / "prompts_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"step": step, "model": model, "system": system, "user": user, "reply": reply},
                           ensure_ascii=False) + "\n")


def call(model, system, payload, step):
    """One request. Returns {id: obj}; {} if this batch failed (it is tried again next round);
    None if this model is finished for this round (daily limit, no access, zero free quota)."""
    user = json.dumps(payload, ensure_ascii=False)
    gem = model.startswith(("gemini", "gemma"))
    extra = {} if gem else {"reasoning_effort": "none" if "qwen" in model else "low"}
    for attempt in range(6):
        try:
            r = client_for(model).chat.completions.create(
                model=model, temperature=0.0, max_tokens=16000 if gem else 4000,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **extra)
            txt = r.choices[0].message.content or ""
            with LOCK:
                log(step, model, system, user, txt)
            body = re.split(r"</thought>|</think>", txt)[-1]          # Gemma / R1 style thinking before the answer
            m = re.search(r"\[\s*\{.*\}\s*\]", body, flags=re.S)
            rows = json.loads(m.group(0)) if m else []
            got = {int(x["id"]): x for x in rows if isinstance(x, dict) and "id" in x}
            if len(got) >= len(payload) * 0.8:
                return got
            print(f"  {model}: only {len(got)}/{len(payload)} back, retrying")
        except Exception as e:
            msg = str(e)
            low = msg.lower()
            if "per day" in low or "perday" in low or "(tpd)" in low or "(rpd)" in low:
                print(f"  {model}: daily limit reached, this worker stops (progress is saved)")
                return None
            if "limit: 0" in low or "error code: 404" in low or "error code: 403" in low or "error code: 400" in low \
                    or "error code: 413" in low:
                print(f"  {model}: not usable on this key ({msg[:60]}), this worker stops")
                return None
            wait = 20 * (attempt + 1)
            print(f"  {model}: {msg[:40]}... waiting {wait}s")
            time.sleep(wait)
    return {}


def run_step(step, system, keys, make_payload, store, batch):
    """keys: list of things to translate; store(key, reply_obj) saves one result. The models work in parallel."""
    queue = [keys[i:i + batch] for i in range(0, len(keys), batch)]
    print(f"[{step}] {len(keys)} left, {len(queue)} requests")

    def worker(model):
        fails = 0
        while True:
            with LOCK:
                if not queue:
                    return
                b = queue.pop(0)
            got = call(model, system, make_payload(b), step)
            if got:
                fails = 0
                for o in got.values():
                    o["_model"] = model
            if got is None or not got:
                with LOCK:
                    queue.append(b)              # give the batch back so a working model can take it
                fails += 1
                if got is None or fails >= 2:    # this model is not working now: stop it for this round
                    if got is not None:
                        print(f"  {model}: failed twice in a row, this worker stops for this round")
                    return
                continue
            with LOCK:
                for i, k in enumerate(b):
                    if i in got:
                        store(k, got[i])
                save()
            time.sleep(13 if model.startswith(("gemini", "gemma")) else 8)   # free per-minute limits

    ts = [threading.Thread(target=worker, args=(m,)) for m in MODELS]
    [t.start() for t in ts]
    [t.join() for t in ts]


P = {"names": {}, "crops": {}, "times": {}}


def save():
    PARTS.write_text(json.dumps(P, ensure_ascii=False, indent=1), encoding="utf-8")


def build(pests):
    """Final lexicon from the cached parts. If the English name starts with the crop (e.g. "persimmon ...") but the
    LLM's Bangla name does not contain that crop's Bangla word, the LLM name is wrong (seen: persimmon -> কুমড়া),
    so the page shows the transliteration instead; the LLM name is kept only for search (bn_llm)."""
    lex, bad_time, bad_name = {}, 0, 0
    for p in pests:
        nm = P["names"].get(p["name"])
        if not nm:
            continue
        ts = []
        for t in p["times"]:
            bn = P["times"].get(t, "")
            if bn and not months_ok(t, bn):
                bn, bad_time = "", bad_time + 1
            ts.append({"en": t, "bn": bn})
        crop, crop_bn = nm["crop_en"], P["crops"].get(nm["crop_en"], "")
        bn = nm["bn"].replace("চাল", "ধান") if crop == "rice" else nm["bn"]
        bn_llm = ""
        if crop and crop_bn and crop in p["name"].lower() and crop_bn[:2] not in bn and nm["bn_tr"]:
            bn_llm, bn, bad_name = bn, nm["bn_tr"], bad_name + 1
        lex[p["name"]] = {"bn": bn, "bn_tr": nm["bn_tr"], "bn_llm": bn_llm, "crop_en": crop, "crop_bn": crop_bn,
                          "n": p["n"], "times": ts, "model": nm.get("model", "")}
    OUT.write_text(json.dumps(lex, ensure_ascii=False, indent=1), encoding="utf-8")
    miss = len(pests) - len(lex)
    crops_left = len({v["crop_en"] for v in P["names"].values() if v["crop_en"]} - set(P["crops"]))
    times_left = len({t for p in pests for t in p["times"]} - set(P["times"]))
    print(f"Lexicon saved: {OUT}  ({len(lex)}/{len(pests)} names; {bad_name} LLM names replaced by transliteration "
          f"(wrong crop); {bad_time} time translations dropped (wrong month))")
    complete = miss == 0 and crops_left == 0 and times_left == 0
    print("ALL DONE" if complete else f"NOT FINISHED: {miss} names, {crops_left} crops, {times_left} times left")
    return complete


def main():
    global P
    if PARTS.exists():
        P = json.loads(PARTS.read_text(encoding="utf-8"))
    d = pd.read_parquet(C.PROCESSED / "documents.parquet")
    d = d[~d.disease.str.startswith("Unknown")]
    pests = []
    for name, g in d.groupby("disease", sort=False):
        times = [t for t in g.time.value_counts().index[:2] if str(t).strip()]
        pests.append({"name": name, "n": int(len(g)), "times": times,
                      "hint": re.sub(r"\s+", " ", str(g.answer.iloc[0]))[:90]})
    pests.sort(key=lambda x: -x["n"])
    info = {p["name"]: p for p in pests}
    if "--build-only" in sys.argv:
        build(pests)
        return 0

    # 1. names
    todo = [p["name"] for p in pests if p["name"] not in P["names"]]

    def store_name(k, r):
        if str(r.get("bn", "")).strip():
            P["names"][k] = {"bn": str(r["bn"]).strip(), "bn_tr": str(r.get("bn_tr") or "").strip(),
                             "crop_en": str(r.get("crop_en") or "").strip().lower(), "model": r.get("_model", "")}
    run_step("pest_lexicon_names", NAME_SYSTEM, todo,
             lambda b: [{"id": i, "name": k, "hint": info[k]["hint"]} for i, k in enumerate(b)], store_name, 30)

    # 2. crops
    crops = sorted({v["crop_en"] for v in P["names"].values() if v["crop_en"]} - set(P["crops"]))
    run_step("pest_lexicon_crops", CROP_SYSTEM, crops,
             lambda b: [{"id": i, "en": k} for i, k in enumerate(b)],
             lambda k, r: P["crops"].__setitem__(k, str(r.get("bn") or "").strip()), 80)

    # 3. times
    times = sorted({t for p in pests for t in p["times"]} - set(P["times"]))
    run_step("pest_lexicon_times", TIME_SYSTEM, times,
             lambda b: [{"id": i, "en": k} for i, k in enumerate(b)],
             lambda k, r: P["times"].__setitem__(k, str(r.get("bn") or "").strip()), 60)

    return 0 if build(pests) else 2          # exit code 2 = not finished (the .bat waits and runs again)


if __name__ == "__main__":
    sys.exit(main())
