"""Bangla support for the chat page: the "flip" pipeline and the autocomplete suggestions.

Flip pipeline (a Bangla question):
  1. Bangla question -> English (gpt-oss-120b, the same prompt as setting F2 in eval_bangla_retrieval.py,
     which kept ~87% of English R@1 on BanglaTAQA).
  2. Pest-name lookup: Bangla pest names found in the question (pest_lexicon.json) are added in English to the
     search text, so the name match of time_aware still works when the translation spells the pest differently.
  3. Normal English RAG: time_aware search + the English RAG prompt (pipeline/rag.py), answer in English.
  4. English answer -> Bangla (gpt-oss-120b). Pesticide names, %, numbers, dilutions and record IDs stay
     exactly in English letters/digits; a check confirms every number and record ID survived.
"""
import json
import re
import time
from functools import lru_cache
from pathlib import Path

from rag import client, clean

TRANSLATE_MODEL = "openai/gpt-oss-120b"
FALLBACK_MODEL = "openai/gpt-oss-20b"        # used when the 120b free daily limit is used up
LEXICON_FILE = Path(__file__).resolve().parent / "data" / "pest_lexicon.json"

# Step 1 prompt: identical to F2 (bangla/translate_fresh.py), so the measured retrieval numbers apply.
Q_TO_EN_SYSTEM = """Translate the Bangla question into English. Keep the exact meaning.
Output only the English question, nothing else."""

# Step 4 prompt
A_TO_BN_SYSTEM = """You translate an English crop-protection answer into simple Bangla for a farmer in Bangladesh.
STRICT RULES:
1. Translate the meaning exactly. Do not add, remove or change any advice.
2. Keep every pesticide, chemical and product name exactly as written, in English letters (e.g. 90% trichlorfon, cypermethrin).
3. Keep every number, %, dose, unit and dilution exactly as written, with English digits (e.g. 1.8%, 1000-fold, 2-3 times, 15 days).
4. Keep every record ID in square brackets exactly as written (e.g. [160_5]).
5. For pest and disease names use the Bangla names in the glossary when given, with the English name once in brackets.
6. Farming words: the rice plant or field = ধান (never চাল); a hill of rice plants = গোছা (never পাহাড়);
   larva = কীড়া; nymph = নিম্ফ (বাচ্চা পোকা); "more than / exceeds" = এর বেশি.
Output only the Bangla answer."""


def is_bangla(text):
    letters = re.findall(r"[A-Za-zঀ-৿]", text or "")
    return bool(letters) and sum("ঀ" <= ch <= "৿" for ch in letters) / len(letters) > 0.3


@lru_cache(maxsize=1)
def lexicon():
    if LEXICON_FILE.exists():
        return json.loads(LEXICON_FILE.read_text(encoding="utf-8"))
    return {}


def _llm(system, user, max_tokens=2500):
    model = TRANSLATE_MODEL
    for attempt in range(4):
        try:
            r = client().chat.completions.create(
                model=model, temperature=0.0, max_tokens=max_tokens, reasoning_effort="low",
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            out = clean(r.choices[0].message.content)
            if out:
                return out
        except Exception as e:
            if attempt == 3:
                raise
            if "per day" in str(e).lower() or "(TPD)" in str(e) or "(RPD)" in str(e):
                model = FALLBACK_MODEL              # daily limit: switch model at once, no waiting
                continue
            time.sleep(10 * (attempt + 1))
    return ""


# ---------------- step 2: pest names in a Bangla question ----------------
def pests_in_text(text, top=2):
    """English names of lexicon pests whose Bangla name (or Bangla transliteration) appears in the text."""
    found = []
    for en, v in lexicon().items():
        for form in (v.get("bn", ""), v.get("bn_tr", "")):
            if len(form) >= 3 and form in text:
                found.append((len(form), v.get("n", 0), en))
                break
    found.sort(reverse=True)               # longest (most specific) match first
    out = []
    for _, _, en in found:
        if en not in out:
            out.append(en)
    return out[:top]


# ---------------- steps 1 + 2 ----------------
def question_to_english(question_bn):
    """Returns (English question for the LLM, search text for the retriever, pest names found)."""
    en = _llm(Q_TO_EN_SYSTEM, question_bn, 600)
    pests = pests_in_text(question_bn)
    extra = [p for p in pests if p.lower() not in en.lower()]
    search = en + (" (pest/disease: " + "; ".join(extra) + ")" if extra else "")
    return en, search, pests


# ---------------- step 4 ----------------
NUM = re.compile(r"\d+(?:[.,]\d+)?")
RID = re.compile(r"\[[^\]]+\]")
BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def check_kept(answer_en, answer_bn):
    """Numbers and record IDs of the English answer that are missing in the Bangla one."""
    bn = answer_bn.translate(BN_DIGITS)
    missing = [n for n in set(NUM.findall(answer_en)) if n not in bn]
    missing += [r for r in set(RID.findall(answer_en)) if r not in answer_bn]
    return sorted(missing)


def answer_to_bangla(answer_en, pest_names=()):
    gloss = [f"{p} = {lexicon()[p]['bn']}" for p in dict.fromkeys(pest_names) if p in lexicon()]
    user = (("Glossary (pest/disease names):\n" + "\n".join(gloss) + "\n\n") if gloss else "") + \
        "English answer:\n" + answer_en
    bn = _llm(A_TO_BN_SYSTEM, user)
    missing = check_kept(answer_en, bn)
    if missing:                                   # one retry that names what was lost
        bn2 = _llm(A_TO_BN_SYSTEM, user + "\n\nIMPORTANT: your last translation lost these, keep them exactly: "
                   + ", ".join(missing))
        m2 = check_kept(answer_en, bn2)
        if len(m2) < len(missing):
            bn, missing = bn2, m2
    return bn, missing


# ---------------- autocomplete ----------------
Q_WORDS = set("""a an the of in on at to for and or is are be my i we how what which when should do can
my our with from about it this that pest disease""".split()) | set(
    "আমার আমি কি কী কিভাবে কীভাবে কেমনে করব করবো করতে হলে হয় হয়েছে লেগেছে ধরেছে দিয়ে দিব দেব কোন কোনো এখন সময় ও এবং".split())


def _words(text):
    return [w for w in re.findall(r"[a-z0-9]+|[ঀ-৿]+", (text or "").lower()) if w not in Q_WORDS]


@lru_cache(maxsize=1)
def _index():
    rows = []
    for en, v in lexicon().items():
        name_words = set(_words(en)) | set(_words(v.get("bn", ""))) | set(_words(v.get("bn_tr", "")))
        crop_words = set(_words(v.get("crop_en", ""))) | set(_words(v.get("crop_bn", "")))
        rows.append((en, v, name_words, crop_words))
    return rows


def _hit(tok, words):
    """2 = the word itself (or the word + a short Bangla suffix: ধানে, ধানের), 1 = only the start of a word."""
    if any(tok == w or (len(w) >= 2 and tok.startswith(w) and len(tok) - len(w) <= 3) for w in words):
        return 2
    return 1 if any(w.startswith(tok) for w in words) else 0


def suggest(text, k=8):
    """Up to k (label, question) pairs for what is typed. Crop words match the crop, other words the pest name;
    ties are broken by how many records the pest has. Each row shows the pest with its most common time."""
    toks = [t for t in _words(text) if len(t) >= 2]
    if not toks:
        return []
    bangla = is_bangla(text)
    scored = []
    for en, v, name_w, crop_w in _index():
        s = sum(3 * _hit(t, name_w) + 2 * _hit(t, crop_w) for t in toks)   # crop words count a bit less than name words
        if s:
            scored.append((s, v.get("n", 0), en, v))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    out = []
    for _, _, en, v in scored[:k]:
        t = (v.get("times") or [{"en": "", "bn": ""}])[0]
        if bangla:
            tm = t.get("bn") or t.get("en", "")
            crop = f" · {v['crop_bn']}" if v.get("crop_bn") else ""
            label = f"{v['bn']} ({en}){crop} · সময়: {tm}"
            q = f"{tm} সময়ে {v['bn']} ({en}) কীভাবে দমন করব?" if tm else f"{v['bn']} ({en}) কীভাবে দমন করব?"
        else:
            crop = f" · {v['crop_en']}" if v.get("crop_en") else ""
            label = f"{en}{crop} · time: {t.get('en', '')}"
            q = f"How should {en} be managed at this time: {t['en']}?" if t.get("en") else f"How should {en} be managed?"
        out.append((label, q))
    return out
