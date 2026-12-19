"""Language-free version of the F1@10 matcher, for answers written in Bangla (or any language).
Pesticide names are written differently in each language (trichlorfon / ট্রিক্লোরফন), but the
strength and the dose are numbers. So an item here is (strength %, set of dose numbers) only:
  "90% crystalline trichlorfon at a 1,000-fold dilution"  -> (90, {1000})
  "৯০% ট্রিক্লোরফন ক্রিস্টাল ১০০০-ভাগে"                    -> (90, {1000})
Bangla digits are turned into 0-9 first. A predicted item is correct if a gold item has the same
strength and shares a dose number (or neither has a dose). Applied the same way to every method.
"""
import re

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
NUM = r"\d[\d,]*(?:\.\d+)?"
PCT = re.compile(rf"({NUM})\s?%")
UNITS = r"fold|times|ভাগ|গুণ|গুন|বার|ফোল্ড|গ্রাম|grams?|g\b|মিলি|ml|mL|kg|কেজি|লিটার"
DOSE = re.compile(rf"({NUM})(?:\s?(?:–|-|to|থেকে)\s?({NUM}))?\s?-?\s?(?:{UNITS})", re.I)


def _num(s):
    return float(s.replace(",", ""))


def normalize(text):
    text = str(text or "").translate(BN_DIGITS).replace("％", "%")
    text = re.sub(r"[   ]", " ", text)
    return re.sub(r"[‐‑‒–—―]", "-", text)


def _doses(window):
    out = set()
    for d in DOSE.finditer(window):
        out.add(_num(d.group(1)))
        if d.group(2):
            out.add(_num(d.group(2)))
    return out


def items(text):
    text = normalize(text)
    found = list(PCT.finditer(text))
    out = []
    for j, m in enumerate(found):
        end = found[j + 1].start() if j + 1 < len(found) else len(text)
        doses = _doses(text[m.end():min(end, m.end() + 120)])
        if not doses:
            start = found[j - 1].end() if j else 0
            doses = _doses(text[max(start, m.start() - 50):m.start()])
        out.append((_num(m.group(1)), doses))
    return out


def _match(p, g):
    return abs(p[0] - g[0]) < 1e-6 and (bool(p[1] & g[1]) or (not p[1] and not g[1]))


def prf(answer, gold_text):
    gold = items(gold_text)
    if not gold:
        return None
    pred = items(answer)
    tp_p = sum(any(_match(p, g) for g in gold) for p in pred)
    tp_g = sum(any(_match(p, g) for p in pred) for g in gold)
    prec = tp_p / len(pred) if pred else 0.0
    rec = tp_g / len(gold)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1, len(pred), len(gold)
