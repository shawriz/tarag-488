# v2 English translation of TAQA from the Chinese original (records + questions).
#
# On Kaggle (2x T4): vLLM, Qwen/Qwen2.5-14B-Instruct-AWQ, tensor_parallel_size=2, dtype float16 (T4 has no
# bf16), temperature 0, batched. If 14B does not load, the notebook runs this script again with
# Qwen/Qwen2.5-7B-Instruct (float16, TP 2). The model used is printed and saved in run_info.json.
#
# Records : disease = the glossary English name (fixed, not translated again); time and answer are translated.
# Questions: the Chinese question only. Glossary names found in it (longest match first) are given to the
#            model as required English names. The gold record (id or text) is NEVER used.
# Checks per item: same numbers / % / dilutions as the Chinese (N倍 -> N-fold), months kept, glossary names
#            present, no Chinese characters left. A failed item gets ONE retry with the reasons.
# Resumable: every finished item is appended to /kaggle/working/v2_records.jsonl or v2_questions.jsonl at
#            once; finished items (also from an earlier run added as input) are skipped.
#
# Pesticides (FIRST step of every run): names on which Groq gpt-oss-120b and Gemini agreed (pesticide_glossary.json)
# are kept; every other Chinese pesticide name is translated once by the same Qwen model (temperature 0, batched).
# The merged list is saved as /kaggle/working/pesticide_glossary_v2.json and its names are required in the records.
# Mixtures are joined with a hyphen ("metalaxyl-mancozeb"): the unchanged F1 matcher cannot read "+" in a name.
# Usage:  python translate_v2.py --model Qwen/Qwen2.5-14B-Instruct-AWQ [--smoke 30] [--part 1|2]
#         --smoke N : N records + N questions spread over the data (not "first N"), output *_smoke.jsonl
#         --part 1  : all questions + the first half of the records;  --part 2 : the second half of the records
#         python translate_v2.py --backend groq --smoke 5      (PC test of prompts and checks, uses .env key)
# Exit code 3 = the model could not be loaded (the notebook then tries the next model).
import argparse
import glob
import json
import os
import re
import sys
import time
import unicodedata

T0 = time.time()
STOP_AFTER_H = 11.0          # Kaggle stops a session at 12 h
CHUNK = 400                  # items per vLLM batch (results are saved after each batch)
CJK = re.compile(r"[㐀-䶿一-鿿]")
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]

RECORD_SYSTEM = """You are a professional Chinese-to-English translator for a crop protection (plant pest and disease) database.
Translate the Chinese record into natural, accurate English. Rules:
1. Use EXACTLY the English pest/disease names given in "names" for those Chinese names (same spelling, every time).
2. Pesticides: use EXACTLY the English names given in "pesticides" (mixtures are written with a hyphen, e.g. metalaxyl-mancozeb). For other pesticides use the standard English common name of the active ingredient (ISO common name), e.g. 多菌灵 = carbendazim, 吡虫啉 = imidacloprid, 代森锰锌 = mancozeb, 石硫合剂 = lime sulfur, 波尔多液 = Bordeaux mixture. If it is only a trade name and you do not know the active ingredient, write the trade name in pinyin with a capital letter.
3. Formulations: 可湿性粉剂 = wettable powder, 乳油 = emulsifiable concentrate, 悬浮剂 = suspension concentrate, 水剂 = aqueous solution, 水分散粒剂 = water-dispersible granules, 颗粒剂 = granules, 微乳剂 = microemulsion, 水乳剂 = emulsion in water, 可溶粉剂 = soluble powder, 烟剂 = smoke agent. Write a product as "50% carbendazim wettable powder".
4. Keep EVERY number, percentage, dose, ratio and range exactly as in the Chinese (only digits, no rounding). Write "N倍液" / "N倍" as "N-fold dilution" (e.g. 1000～1500倍液 = 1000-1500-fold dilution). 1万 = 10000.
5. Months: write month names (3月 = March, 3月下旬 = late March, 11月至翌年2月 = November to February of the next year).
6. Do not add, drop or explain anything.
7. Translate EVERY Chinese word, including the last sentence. The output must contain NO Chinese characters at all.
Output ONLY a JSON object: {"time": "<English time/stage>", "answer": "<English answer>"}"""

RECORD_EXAMPLE = [
    {"role": "user", "content": json.dumps({"disease_zh": "苹果腐烂病", "disease_en": "apple Valsa canker",
        "names": {"苹果腐烂病": "apple Valsa canker"}, "pesticides": {"甲基硫菌灵": "thiophanate-methyl"},
        "time": "3月下旬至4月上旬",
        "answer": "3月下旬至4月上旬是发病盛期，易诱发腐烂病。刮除病斑后涂抹70%甲基硫菌灵可湿性粉剂50倍液，每隔10～15天1次，连涂2～3次。"},
        ensure_ascii=False)},
    {"role": "assistant", "content": json.dumps({"time": "late March to early April",
        "answer": "Late March to early April is the peak period, when apple Valsa canker is easily induced. After scraping "
                  "off the lesions, paint them with 70% thiophanate-methyl wettable powder at a 50-fold dilution, once every "
                  "10-15 days, 2-3 times in a row."})}]

QUESTION_SYSTEM = """You are a professional Chinese-to-English translator for farmers' questions about crop pests and diseases.
Translate the Chinese question into natural, accurate English. Rules:
1. Use EXACTLY the English pest/disease names given in "names" for those Chinese names (same spelling).
2. Keep every time expression: month names for months (3月 = March, 5月下旬 = late May), crop stages (花期 = flowering stage, 苗期 = seedling stage, 采后 = post-harvest), seasons.
3. Keep every number exactly. Do not add or drop information. Keep it a question.
4. Translate EVERY Chinese word. The output must contain NO Chinese characters at all.
Output ONLY a JSON object: {"question": "<English question>"}"""

QUESTION_EXAMPLE = [
    {"role": "user", "content": json.dumps({"names": {"苹果腐烂病": "apple Valsa canker"},
                                            "question": "进入花期，苹果腐烂病是不是更容易得上？我该提前做些什么准备？"}, ensure_ascii=False)},
    {"role": "assistant", "content": json.dumps({"question": "When the flowering stage begins, is apple Valsa canker more "
                                                             "likely to occur? What should I prepare in advance?"})}]


# ---------------------------------------------------------------- helpers
def find(name, local_dirs):
    for d in local_dirs:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return hits[0] if hits else None


def read_json(path):
    text = open(path, encoding="utf-8-sig").read()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(l.lstrip("﻿")) for l in text.splitlines() if l.strip()]


def read_jsonl(path):
    if not path or not os.path.exists(path):
        return []
    return [json.loads(l.strip().lstrip("﻿")) for l in open(path, encoding="utf-8-sig") if l.strip()]


def glossary_matches(text_zh, glossary):
    names = sorted((k for k in glossary if len(k) >= 2), key=len, reverse=True)
    taken = [False] * len(text_zh)
    found = []
    for n in names:
        start = text_zh.find(n)
        while start != -1:
            if not any(taken[start:start + len(n)]):
                for i in range(start, start + len(n)):
                    taken[i] = True
                if n not in [f[0] for f in found]:
                    found.append((n, glossary[n]["en"]))
            start = text_zh.find(n, start + 1)
    return found


_QCACHE = {}


def question_names(q, glossary):
    """Glossary names in a question: direct matches (longest first), then names written apart as crop + disease,
    e.g. 花生 ... 立枯病 -> 花生立枯病 (both parts must be in the question and not inside a direct match)."""
    if q in _QCACHE:
        return _QCACHE[q]
    found = glossary_matches(q, glossary)
    taken = [False] * len(q)
    for zh, _ in found:
        i = q.find(zh)
        while i != -1:
            for k in range(i, i + len(zh)):
                taken[k] = True
            i = q.find(zh, i + 1)

    END = set("吗呢吧啊么？?，,。.、！!；;：:的了会该要怎如有是在和与及或时期等呀")

    def free(part, boundary=False):
        i = q.find(part)
        while i != -1:
            j = i + len(part)
            if not any(taken[i:j]) and (not boundary or j == len(q) or q[j] in END or not CJK.match(q[j])):
                return True
            i = q.find(part, i + 1)
        return False
    best = None
    for n in glossary:
        if len(n) < 4 or n in q:
            continue
        for k in range(1, len(n) - 1):
            a, b = n[:k], n[k:]
            if len(b) >= 2 and (len(a) >= 2 or len(n) <= 5) and free(a) and free(b, boundary=True) and q.find(a) < q.rfind(b):
                if best is None or len(n) > len(best):
                    best = n
                break
    if best:
        found = found + [(best, glossary[best]["en"])]
    _QCACHE[q] = found
    return found


def _n(s):
    s = s.replace(",", "").rstrip(".")
    try:
        return format(float(s), "g")
    except ValueError:
        return s


def zh_norm(text):
    t = unicodedata.normalize("NFKC", text).replace("∶", ":").replace("：", ":")
    t = re.sub(r"(?<=\d)[ \u2009\u00a0\u202f,](?=\d{3}(?!\d))", "", t)      # "1 000" / "1,000" -> "1000"
    while True:                                                            # "5、6月" -> "5月、6月"
        t2 = re.sub(r"(?<!\d)(\d{1,2})\s*([、，,和及与])\s*(\d{1,2})\s*月", r"\1月\2\3月", t)
        if t2 == t:
            break
        t = t2
    t = re.sub(r"(?<=[a-zA-Z])[23](?![0-9])", "", t)                      # m2 / hm2 / m3 = unit superscripts
    t = re.sub(r"(?<![\d.])1\s*(?=[次遍回])", "", t)                         # "1次" = once (often implied)
    # "每隔7~10天(喷施)1次" = "every 7-10 days": the "1" (once) carries no extra information
    t = re.sub(r"(天|日|周|星期)\s*(?:左右)?\s*(?:喷施|喷药|喷洒|喷雾|施药|用药|防治|喷|施|灌)?\s*1\s*次", r"\1", t)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*万", lambda m: _n(str(float(m.group(1)) * 10000)), t)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*千(?!克|米|瓦)", lambda m: _n(str(float(m.group(1)) * 1000)), t)
    return t


def en_norm(text):
    t = unicodedata.normalize("NFKC", text)
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    return re.sub(r"[‐‑‒–—―]", "-", t)


WORDNUM = {"once": [1], "one": [1], "single": [1], "first": [1], "twice": [2], "two": [2], "second": [2],
           "three": [3], "thrice": [3], "third": [3], "thirds": [3], "four": [4], "fourth": [4], "quarter": [4],
           "five": [5], "fifth": [5], "six": [6], "sixth": [6], "seven": [7], "seventh": [7], "eight": [8],
           "eighth": [8], "nine": [9], "ninth": [9], "ten": [10], "tenth": [10], "half": [0.5, 1, 2],
           "halves": [2], "hundred": [100], "thousand": [1000]}


def name_norm(text):
    """For name comparison: lower case, every kind of hyphen/space the same, no plural s at word ends."""
    t = unicodedata.normalize("NFKC", text).lower()
    t = re.sub(r"[‐‑‒–—―\-_/]+", " ", t)
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    words = [re.sub(r"(ies)$", "y", w) if len(w) > 4 else w for w in t.split()]
    words = [re.sub(r"(?<=[a-z]{3})(es|s)$", "", w) if not w.endswith("ss") else w for w in words]
    return " " + " ".join(words) + " "
RANGE = r"(\d+(?:\.\d+)?)(?:\s*[~\-—至到]\s*(\d+(?:\.\d+)?))?"


def check(zh, en, names, pesticides=()):
    """Returns a list of problems (empty = pass)."""
    probs = []
    if not en.strip():
        return ["empty translation"]
    if CJK.search(en):
        probs.append("Chinese characters left: " + "".join(CJK.findall(en))[:20])
    z, e = zh_norm(zh), en_norm(en)
    # months (N月, also ranges like 1～2月); "3个月" is a duration, not a month
    month_nums = set()
    for m in re.finditer(r"(\d{1,2})(?:\s*[~\-—至到]\s*(\d{1,2}))?\s*月(?!份?\s*\d)", z):
        for g in m.groups():
            if g and 1 <= int(g) <= 12:
                month_nums.add(int(g))
    low = e.lower()
    miss_m = [MONTHS[k - 1].title() for k in sorted(month_nums) if MONTHS[k - 1] not in low]
    if miss_m:
        probs.append("missing month(s): " + ", ".join(miss_m))
    # N倍 -> N-fold
    zf = {_n(g) for m in re.finditer(r"(?<![\d.:])" + RANGE + r"\s*倍", z) for g in m.groups() if g}
    ef = {_n(g) for m in re.finditer(r"(\d+(?:\.\d+)?)(?:\s*(?:-|to|~)\s*(\d+(?:\.\d+)?))?\s*-?\s*(?:fold|times)", e) for g in m.groups() if g}
    if zf - ef:
        probs.append("dilution not written as N-fold: " + ", ".join(sorted(zf - ef)))
    # percentages
    zp = {_n(g) for m in re.finditer(RANGE + r"\s*%", z) for g in m.groups() if g}
    ep = {_n(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*%", e)} | {_n(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*(?:-|to)\s*\d+(?:\.\d+)?\s*%", e)}
    if zp - ep:
        probs.append("percentage(s) missing: " + ", ".join(sorted(zp - ep)))
    # all other numbers (months excluded, they become names)
    z_nomonth = re.sub(r"(\d{1,2})(?:\s*[~\-—至到]\s*(\d{1,2}))?\s*月(?!份?\s*\d)", " ", z)
    zn = {_n(x) for x in re.findall(r"\d+(?:\.\d+)?", z_nomonth)}
    en_nums = {_n(x) for x in re.findall(r"\d+(?:\.\d+)?", e)}
    en_nums |= {_n(str(v)) for w, vs in WORDNUM.items() if re.search(rf"\b{w}\b", low) for v in vs}
    en_nums |= {_n(x) for x in re.findall(r"(\d+)(?:st|nd|rd|th)\b", e)}
    miss = zn - en_nums
    if miss:
        probs.append("number(s) missing: " + ", ".join(sorted(miss)))
    for zh_name, en_name in names:
        if name_norm(en_name) not in name_norm(e):
            probs.append(f'pest name "{en_name}" (for {zh_name}) not used')
    for zh_name, en_name in pesticides:
        if not all(name_norm(p) in name_norm(e) for p in en_name.split("+")):
            probs.append(f'pesticide name "{en_name}" (for {zh_name}) not used')
    return probs


def parse(text, key):
    body = re.split(r"</think>", text or "")[-1]
    m = re.search(r"\{.*\}", body, flags=re.S)
    if m:
        try:
            o = json.loads(m.group(0))
            if isinstance(o, dict):
                return o
        except json.JSONDecodeError:
            pass
    return None


# ---------------------------------------------------------------- model backends
class VLLM:
    def __init__(self, model):
        from vllm import LLM, SamplingParams
        kw = dict(model=model, tensor_parallel_size=int(os.environ.get("TP", "2")), dtype="float16",
                  max_model_len=4096, gpu_memory_utilization=0.90, enforce_eager=True, seed=0)
        if "awq" in model.lower():
            kw["quantization"] = "awq"
        self.llm = LLM(**kw)
        self.sp = SamplingParams(temperature=0.0, max_tokens=1500)
        self.name = model

    def run(self, convs):
        outs = self.llm.chat(convs, self.sp, use_tqdm=True)
        return [o.outputs[0].text for o in outs]


class Groq:            # PC smoke test only (tests the prompts and checks, not the Kaggle model)
    def __init__(self, model="openai/gpt-oss-120b"):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "v2"))
        from common_v2 import groq_client, groq_chat
        self.cl, self.chat, self.name = groq_client(), groq_chat, "groq:" + model
        self.model = model

    def run(self, convs):
        return [self.chat(self.cl, self.model, c, max_tokens=3000) for c in convs]


# ---------------------------------------------------------------- jobs
PESTICIDES = {}          # zh -> {"en": ...}; filled in main (Groq+Gemini agreed names, the rest from Qwen)

PEST_SYSTEM = """You translate one Chinese pesticide name (from Chinese crop-protection advice) into English.
Give the ISO / standard English common name of the ACTIVE INGREDIENT only, lower case: no strength %, no formulation
(the text keeps those separately), e.g. 多菌灵 -> carbendazim, 敌敌畏 -> dichlorvos, 辛硫磷 -> phoxim,
甲基托布津 -> thiophanate-methyl, 溴氰菊酯 -> deltamethrin, 氰戊菊酯 -> fenvalerate, 乐果 -> dimethoate.
Mixtures (· or two ingredients): join the active ingredients with a hyphen, e.g. 甲霜·锰锌 -> metalaxyl-mancozeb.
Trade names: give the active ingredient(s) if you know them, else the trade name in pinyin with a capital letter.
Never use Chinese characters. Output ONLY a JSON object: {"en": "<name>"}"""
FORM_WORDS = re.compile(r"\s*\b(?:wettable powders?|emulsifiable concentrates?|suspension concentrates?|aqueous solutions?|"
                        r"soluble powders?|water[- ]dispersible granules?|granules?|microemulsions?|emulsions?|"
                        r"powders?|dusts?|smoke agents?|EC|WP|SC|WG|WDG|SL|SP|ME|EW|GR|AS)\b\.?$", re.I)


def clean_pest_name(en):
    """Glossary form of a pesticide name: no %, no formulation word, mixtures joined with '-', no Chinese."""
    en = re.sub(r"^\s*\d+(?:\.\d+)?\s*%\s*", "", str(en or "")).strip().strip('."\'')
    for _ in range(2):
        en = FORM_WORDS.sub("", en).strip()
    en = re.sub(r"\s*(?:\+|·|/|\band\b)\s*", "-", en)
    en = re.sub(r"\s+", " ", en)
    if not en or CJK.search(en) or len(en) > 80 or re.search(r"\d+\s*%", en):
        return ""
    return en


def build_pesticide_glossary(backend, docs, pin, out_path):
    """Agreed Groq+Gemini names win; all other names are translated once by `backend` (Qwen in vLLM)."""
    ctx = {}
    for d in docs:                                   # one short example sentence per name, from the records
        for n in pin:
            if n not in ctx and n in d["answer"]:
                i = d["answer"].find(n)
                ctx[n] = d["answer"][max(0, i - 25): i + len(n) + 25]
    todo = [n for n, v in pin.items() if not (v.get("agreed") and clean_pest_name(v["en"]))]
    raw = backend.run([[{"role": "system", "content": PEST_SYSTEM},
                        {"role": "user", "content": json.dumps({"name": n, "example": ctx.get(n, "")}, ensure_ascii=False)}]
                       for n in todo]) if todo else []
    merged, bad = {}, 0
    for n, v in pin.items():
        if v.get("agreed") and clean_pest_name(v["en"]):
            merged[n] = {"en": clean_pest_name(v["en"]), "source": "groq+gemini (agreed)", "mentions": v.get("mentions")}
    for n, txt in zip(todo, raw):
        en = clean_pest_name((parse(txt, "en") or {}).get("en", ""))
        if en:
            merged[n] = {"en": en, "source": "qwen", "mentions": pin[n].get("mentions")}
        else:
            bad += 1
    json.dump(merged, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"PESTICIDE GLOSSARY: {sum(v['source'] != 'qwen' for v in merged.values())} names from Groq+Gemini, "
          f"{sum(v['source'] == 'qwen' for v in merged.values())} from Qwen, {bad} unusable replies (left free) "
          f"-> {out_path}", flush=True)
    return merged


def record_conv(rec, gl, retry=None):
    names = glossary_matches(rec["answer"], gl)
    pest = glossary_matches(rec["answer"], PESTICIDES)
    disease_en = gl.get(rec["disease"].strip(), {}).get("en", "")
    payload = {"disease_zh": rec["disease"], "disease_en": disease_en, "names": {a: b for a, b in names},
               "pesticides": {a: b for a, b in pest}, "time": rec["time"], "answer": rec["answer"]}
    msgs = [{"role": "system", "content": RECORD_SYSTEM}] + RECORD_EXAMPLE + \
           [{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    if retry:
        msgs += [{"role": "assistant", "content": retry[0]},
                 {"role": "user", "content": "Your translation has these problems: " + "; ".join(retry[1]) +
                  ". Fix them and output the corrected JSON object only."}]
    return msgs, names, disease_en


def question_conv(q_zh, gl, retry=None):
    names = question_names(q_zh, gl)
    payload = {"names": {a: b for a, b in names}, "question": q_zh}
    msgs = [{"role": "system", "content": QUESTION_SYSTEM}] + QUESTION_EXAMPLE + \
           [{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    if retry:
        msgs += [{"role": "assistant", "content": retry[0]},
                 {"role": "user", "content": "Your translation has these problems: " + "; ".join(retry[1]) +
                  ". Fix them and output the corrected JSON object only."}]
    return msgs, names


def rec_probs(r, o, en_t, en_a, names):
    if not o:
        return ["no JSON in reply"]
    probs = check(r["answer"], en_a, names, glossary_matches(r["answer"], PESTICIDES))
    if r["time"].strip():
        probs += ["time: " + p for p in check(r["time"], en_t, [])]
    return probs


def third_attempt_note(problems, names, pest=()):
    """Attempt 3: a fresh conversation whose user message ends with the exact required terms and the problems."""
    req = [f'"{en}" (for {zh})' for zh, en in list(names) + list(pest)]
    note = "\n\nIMPORTANT, an earlier translation of this text was rejected because: " + "; ".join(problems) + "."
    if req:
        note += " You MUST use these exact English terms, spelled exactly like this: " + ", ".join(req) + "."
    note += " Keep every number. Translate every Chinese word. Output only the JSON object."
    return note


def _attempts(items, first, again, third, judge, backend):
    """Runs attempt 1 for all items, attempt 2 (multi-turn, with the problems) and attempt 3 (fresh conversation
    with the exact required terms) only for the items that still fail. Keeps the best attempt (fewest problems).
    Returns rows; rows that still fail are kept and flagged v2_check_failed = True (never dropped)."""
    raw = backend.run([first(x) for x in items])
    best = []
    for x, txt in zip(items, raw):
        out, probs = judge(x, txt)
        best.append({"out": out, "probs": probs, "txt": txt, "first": probs, "attempts": 1})
    for k, make in ((2, again), (3, third)):
        todo = [i for i, b in enumerate(best) if b["probs"]]
        if not todo:
            break
        raw = backend.run([make(items[i], best[i]) for i in todo])
        for i, txt in zip(todo, raw):
            out, probs = judge(items[i], txt)
            best[i]["attempts"] = k
            if out is not None and (best[i]["out"] is None or len(probs) < len(best[i]["probs"])):
                best[i].update(out=out, probs=probs, txt=txt)
    return best


def do_records(items, gl, backend):
    """items: docs.zh rows."""
    def first(r):
        return record_conv(r, gl)[0]

    def again(r, b):
        return record_conv(r, gl, (b["txt"], b["probs"]))[0]

    def third(r, b):
        msgs, names, _ = record_conv(r, gl)
        msgs[-1] = {**msgs[-1], "content": msgs[-1]["content"] + third_attempt_note(
            b["probs"], names, glossary_matches(r["answer"], PESTICIDES))}
        return msgs

    def judge(r, txt):
        o = parse(txt, "answer") or {}
        en_t, en_a = str(o.get("time", "")), str(o.get("answer", ""))
        return ({"time": en_t, "answer": en_a} if o else None), rec_probs(r, o, en_t, en_a, glossary_matches(r["answer"], gl))
    rows = []
    for r, b in zip(items, _attempts(items, first, again, third, judge, backend)):
        out = b["out"] or {"time": "", "answer": ""}
        rows.append({"doc": r["doc"], "disease": record_conv(r, gl)[2], "time": out["time"], "answer": out["answer"],
                     "first_try_problems": b["first"], "retried": b["attempts"] > 1, "attempts": b["attempts"],
                     "problems": b["probs"], "passed": not b["probs"], "v2_check_failed": bool(b["probs"]),
                     "model": backend.name})
    return rows


def do_questions(items, gl, backend):
    """items: list of (src_key, chinese question)."""
    def first(x):
        return question_conv(x[1], gl)[0]

    def again(x, b):
        return question_conv(x[1], gl, (b["txt"], b["probs"]))[0]

    def third(x, b):
        msgs, names = question_conv(x[1], gl)
        msgs[-1] = {**msgs[-1], "content": msgs[-1]["content"] + third_attempt_note(b["probs"], names)}
        return msgs

    def judge(x, txt):
        o = parse(txt, "question") or {}
        en = str(o.get("question", ""))
        return ({"query": en} if o else None), (["no JSON in reply"] if not o else []) + check(x[1], en, question_names(x[1], gl))
    rows = []
    for (key, q), b in zip(items, _attempts(items, first, again, third, judge, backend)):
        rows.append({"src": key, "query_zh": q, "query": (b["out"] or {"query": ""})["query"],
                     "names": question_names(q, gl), "first_try_problems": b["first"], "retried": b["attempts"] > 1,
                     "attempts": b["attempts"], "problems": b["probs"], "passed": not b["probs"],
                     "v2_check_failed": bool(b["probs"]), "model": backend.name})
    return rows


def stats(rows):
    from collections import Counter
    c = Counter()
    for r in rows:
        for p in r["problems"]:
            c[re.sub(r'"[^"]*"', "", re.sub(r"[:(].*", "", p)).replace("  ", " ").strip()] += 1
    n = len(rows) or 1
    return {"items": len(rows),
            "passed_first_try": sum(not r["first_try_problems"] for r in rows),
            "passed_after_retry": sum(r["retried"] and r["passed"] for r in rows),
            "passed_at_attempt_3": sum(r.get("attempts") == 3 and r["passed"] for r in rows),
            "failed_after_retry": sum(not r["passed"] for r in rows),
            "pass_rate": round(sum(r["passed"] for r in rows) / n, 4),
            "problems_left_by_type": dict(c.most_common())}


# ---------------------------------------------------------------- main
FIRST_SMOKE = {"records": ["1_1", "1_2", "2_1", "3_1", "3_2"],              # the first Kaggle smoke run's items
               "questions": ["q1_10982", "q1_2963", "q1_9974", "q1_13231", "q1_7382"]}


def smoke_sample(docs, qzh, n, speed):
    """n review items per kind (first-smoke items + random, questions spread over the 4 time categories),
    filled up to `speed` items per kind so one full-size batch is timed. Seeded, never "first N"."""
    import random
    rnd = random.Random(0)
    rec = [d for d in docs if d["doc"] in FIRST_SMOKE["records"]]
    pool = [d for d in docs if d["doc"] not in FIRST_SMOKE["records"]]
    rnd.shuffle(pool)
    k = max(0, n - len(rec))
    rec_review = rec + pool[:k]
    rec_all = rec_review + pool[k:k + max(0, speed - len(rec_review))]
    keys = [k for k in FIRST_SMOKE["questions"] if k in qzh]
    by_cat = {}
    for k, v in qzh.items():
        if k not in keys:
            by_cat.setdefault(v["time_category"], []).append(k)
    for v in by_cat.values():
        rnd.shuffle(v)
    spread = [k for group in zip(*[by_cat[c] for c in sorted(by_cat)]) for k in group]   # 1,2,3,4,1,2,3,4,...
    k = max(0, n - len(keys))
    q_review = keys + spread[:k]
    q_all = q_review + spread[k:k + max(0, speed - len(q_review))]
    return rec_all, [(k, qzh[k]["query_zh"]) for k in q_all], {d["doc"] for d in rec_review}, set(q_review)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct-AWQ")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "groq"])
    ap.add_argument("--smoke", type=int, default=0, help="N review records + N review questions")
    ap.add_argument("--speed", type=int, default=0, help="smoke only: fill up to this many items per kind for timing")
    ap.add_argument("--part", type=int, default=0, choices=[0, 1, 2], help="1 = questions + first half of records, 2 = rest")
    ap.add_argument("--out", default="/kaggle/working" if os.path.isdir("/kaggle/working") else None)
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    proj = os.path.abspath(os.path.join(here, ".."))
    out = a.out or os.path.join(proj, "data", "v2", "kaggle_smoke_pc")
    local = ([out] if a.backend == "groq" else []) + [os.path.join(proj, "data", "v2"), os.path.join(proj, "data", "raw")]
    os.makedirs(out, exist_ok=True)
    tag = "_smoke" if a.smoke else (f"_part{a.part}" if a.part else "")
    rec_out, q_out = os.path.join(out, f"v2_records{tag}.jsonl"), os.path.join(out, f"v2_questions{tag}.jsonl")

    paths = {n: find(n, local) for n in ("docs.zh.json", "pest_glossary.json", "questions_zh.json", "pesticide_glossary.json")}
    if not all(paths.values()):
        print("Missing input files:", [n for n, p in paths.items() if not p])
        print("Add the dataset v2-translate-input (Add Input) to this notebook (use the NEWEST version of the dataset).")
        sys.exit(1)
    docs = read_json(paths["docs.zh.json"])
    gl = read_json(paths["pest_glossary.json"])
    qzh = read_json(paths["questions_zh.json"])
    pin = read_json(paths["pesticide_glossary.json"])
    pg_path = os.path.join(out, "pesticide_glossary_v2.json")
    # a glossary made earlier (this run, or part 1 added as input) is reused, so every part uses the same names
    earlier = [pg_path] + [f for f in glob.glob("/kaggle/input/**/pesticide_glossary_v2.json", recursive=True)
                           if not a.smoke]
    earlier = next((f for f in earlier if os.path.exists(f)), None)
    if earlier:
        PESTICIDES.update(read_json(earlier))
        if earlier != pg_path:
            json.dump(PESTICIDES, open(pg_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"pesticide glossary reused from {earlier}: {len(PESTICIDES)} names", flush=True)
    print(f"records {len(docs)} | pest names {len(gl)} | pesticide names in records {len(pin)} | questions {len(qzh)}",
          flush=True)

    done_r, done_q = {}, {}
    old = [rec_out, q_out]
    if not a.smoke:      # resume from any earlier full/part run added as input (smoke runs are not reused)
        old += [f for f in glob.glob("/kaggle/input/**/v2_*.jsonl", recursive=True) if "smoke" not in f]
    for f in old:
        for r in read_jsonl(f):
            (done_r if "doc" in r else done_q)[r.get("doc") or r.get("src")] = r
    review_r, review_q = set(), set()
    if a.smoke:
        rec_sel, q_sel, review_r, review_q = smoke_sample(docs, qzh, a.smoke, max(a.speed, a.smoke))
    else:
        half = (len(docs) + 1) // 2
        rec_sel = docs if a.part == 0 else (docs[:half] if a.part == 1 else docs[half:])
        q_sel = [] if a.part == 2 else [(k, v["query_zh"]) for k, v in qzh.items()]
        # rows of this part from an earlier run (Input) are copied into the working files, so the Output is complete
        want_r, want_q = {d["doc"] for d in rec_sel}, {k for k, _ in q_sel}
        for f, d, want in ((rec_out, done_r, want_r), (q_out, done_q, want_q)):
            have = {r.get("doc") or r.get("src") for r in read_jsonl(f)}
            with open(f, "a", encoding="utf-8") as fh:
                for k, r in d.items():
                    if k not in have and k in want:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    rec_todo = [r for r in rec_sel if r["doc"] not in done_r]
    q_todo = [(k, q) for k, q in q_sel if k not in done_q]
    print(f"this run: {len(rec_sel)} records, {len(q_sel)} questions | already done: "
          f"{len(rec_sel) - len(rec_todo)} records, {len(q_sel) - len(q_todo)} questions", flush=True)
    timing = {"records": [0.0, 0], "questions": [0.0, 0]}
    load_s = 0.0
    if not rec_todo and not q_todo:
        print("Nothing left to translate.")
    else:
        t_load = time.time()
        try:
            backend = VLLM(a.model) if a.backend == "vllm" else Groq()
        except Exception as e:
            print("MODEL LOAD FAILED:", repr(e)[:500], flush=True)
            sys.exit(3)
        load_s = time.time() - t_load
        print(f"MODEL USED: {backend.name} (loaded in {load_s / 60:.1f} min)", flush=True)
        if not PESTICIDES:                       # FIRST step: complete the pesticide glossary with the same model
            t = time.time()
            PESTICIDES.update(build_pesticide_glossary(backend, docs, pin, pg_path))
            print(f"pesticide glossary made in {(time.time() - t) / 60:.1f} min", flush=True)
        json.dump({"model": backend.name, "backend": a.backend, "smoke": a.smoke, "part": a.part,
                   "model_load_minutes": round(load_s / 60, 1), "started": time.strftime("%Y-%m-%d %H:%M:%S")},
                  open(os.path.join(out, f"run_info{tag}.json"), "w"), indent=1)
        # questions first (small, needed by every later step), then records
        for kind, todo, fn, path in (("questions", q_todo, do_questions, q_out), ("records", rec_todo, do_records, rec_out)):
            for i in range(0, len(todo), CHUNK):
                if (time.time() - T0) / 3600 > STOP_AFTER_H:
                    print("11 h reached: stopping. Run the notebook again with this output added as input.", flush=True)
                    break
                t = time.time()
                rows = fn(todo[i:i + CHUNK], gl, backend)
                dt = time.time() - t
                timing[kind][0] += dt
                timing[kind][1] += len(rows)
                with open(path, "a", encoding="utf-8") as fh:
                    for r in rows:
                        if a.smoke:
                            r["review"] = (r.get("doc") in review_r) or (r.get("src") in review_q)
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                n = min(i + CHUNK, len(todo))
                print(f"{kind}: {n}/{len(todo)} done, this batch {dt:.0f}s ({dt / max(1, len(rows)):.2f}s per item, "
                      f"incl. retries), total {(time.time() - T0) / 60:.1f} min", flush=True)
    rr, qq = read_jsonl(rec_out), read_jsonl(q_out)
    st = {"records": stats(rr), "questions": stats(qq), "records_in_this_run": len(rec_sel),
          "questions_in_this_run": len(q_sel), "records_total": len(docs), "questions_total": len(qzh),
          "minutes_this_run": round((time.time() - T0) / 60, 1), "model_load_minutes": round(load_s / 60, 1)}
    if a.smoke:
        st["review_sample"] = {"records": stats([r for r in rr if r.get("review")]),
                               "questions": stats([q for q in qq if q.get("review")])}
    sp = {k: (v[0] / v[1] if v[1] else None) for k, v in timing.items()}
    st["seconds_per_item_without_model_load"] = {k: (round(v, 3) if v else None) for k, v in sp.items()}
    if a.smoke and sp["records"] and sp["questions"]:
        gen_h = (sp["records"] * len(docs) + sp["questions"] * len(qzh)) / 3600
        st["estimate_full_run_hours"] = {"generation": round(gen_h, 2), "plus_install_and_model_load": round(gen_h + 0.4, 2),
                                         "batch_size_timed": {k: v[1] for k, v in timing.items()},
                                         "advice": "one run" if gen_h + 0.4 <= 9 else "split into PART 1 and PART 2"}
        print("ESTIMATE FOR THE FULL RUN:", json.dumps(st["estimate_full_run_hours"]), flush=True)
    json.dump(st, open(os.path.join(out, f"translate_stats{tag}.json"), "w"), indent=1)
    print(json.dumps(st, indent=1), flush=True)
    complete = {r["doc"] for r in rr} >= {d["doc"] for d in rec_sel} and {q["src"] for q in qq} >= {k for k, _ in q_sel}
    print("ALL DONE: download the files from the Output tab." if complete else
          "NOT FINISHED YET: see README_V2.md (run again with this output as input).", flush=True)


if __name__ == "__main__":
    main()
