"""Paper-style end-to-end metric (TARAG Eq. 17-18): precision, recall and F1 of
PESTICIDE + DOSAGE pairs in a generated answer, against the correct record(s).

The paper counts a true positive when a pesticide AND its dosage are correct and fit the time,
but it does not say how it matched them. We match automatically, so anyone can re-run it:
  1. Pull (strength %, product name, dilution or amount) items out of text with patterns,
     e.g. "50% carbendazim wettable powder at a 500 times dilution" -> (50, carbendazim, 500).
  2. A predicted item is correct if a gold item has the same strength %, shares at least half of
     the name words, and shares at least one dose number.
Time fit is handled by the gold side: gold items come only from the record(s) for the asked time.
Questions whose correct record has no pesticide are skipped (reported as a count).
"""
import re

FORMS = (r"wettable powders?|emulsifiable concentrates?|emulsions?|suspension concentrates?|suspensions?|"
         r"soluble powders?|soluble concentrates?|water[- ]dispersible granules?|dispersible granules?|"
         r"granules?|aqueous solutions?|solutions?|microemulsions?|oil|powders?|dusts?|agents?|"
         r"water agents?|smoke agents?|fumigants?|paste|baits?|EC|WP|SC|WG|WDG|SL|SP|ME|EW|GR")
ITEM = re.compile(rf"(\d+(?:\.\d+)?)\s?%\s+([A-Za-z][A-Za-z0-9·'’\- ]{{1,60}}?)\s+(?:{FORMS})\b", re.I)
DOSE = re.compile(r"(\d[\d,]*(?:\.\d+)?)(?:\s?(?:–|-|to)\s?(\d[\d,]*(?:\.\d+)?))?\s?(?:-?\s?fold|\s?times|\s?(?:g|ml|mL|kg|grams?)\b)", re.I)
STOP = {"or", "and", "the", "a", "an", "of", "with", "use", "spray", "apply", "mix", "per"}


def _num(s):
    return float(s.replace(",", ""))


def normalize(text):
    """LLM answers use narrow spaces, non-breaking hyphens and markdown: make them plain."""
    text = str(text or "")
    text = re.sub(r"[   ]", " ", text)
    text = re.sub(r"[‐‑‒–—―]", "-", text)
    return re.sub(r"[*_`【】\[\]]", " ", text)


def _doses(window):
    out = set()
    for d in DOSE.finditer(window):
        out.add(_num(d.group(1)))
        if d.group(2):
            out.add(_num(d.group(2)))
    return out


# v2 (8 Dec): also catch products written WITHOUT the formulation word, e.g.
# "30% basic copper sulfate (400-fold dilution)". Found when a correct 14B answer scored 0.
# Used only where the strict pattern found nothing, applied the same way to gold and answers.
ITEM_NOFORM = re.compile(
    r"(\d+(?:\.\d+)?)\s?%\s+(?!(?:of|or|to|and|more|above|below|less|humidity|the)\b)"
    r"([A-Za-z][A-Za-z0-9·'’\- ]{1,50}?)(?=\s*(?:\(|,|;|\bat\b|\bdiluted\b|\d))", re.I)


def _spans(text):
    """(start, end, strength, raw name) for every product, strict pattern first."""
    strict = [(m.start(), m.end(), m.group(1), m.group(2)) for m in ITEM.finditer(text)]
    extra = [(m.start(), m.end(), m.group(1), m.group(2)) for m in ITEM_NOFORM.finditer(text)
             if not any(s <= m.start() < e or m.start() <= s < m.end() for s, e, _, _ in strict)]
    return sorted(strict + extra)


def items(text):
    """List of (strength, name words, set of dose numbers).
    The dose is looked for after the product (up to the next product), and if none is found there,
    just before it, for sentences like "a 1500-fold dilution of 20% cypermethrin EC"."""
    text = normalize(text)
    out = []
    matches = _spans(text)
    for j, (m_start, m_end, pct, raw) in enumerate(matches):
        end = matches[j + 1][0] if j + 1 < len(matches) else len(text)
        doses = _doses(text[m_end:min(end, m_end + 120)])
        if not doses:
            start = matches[j - 1][1] if j else 0
            doses = _doses(text[max(start, m_start - 50):m_start])
        name = {w for w in re.findall(r"[a-z0-9]+", raw.lower()) if w not in STOP}
        if name:
            out.append((float(pct), name, doses))
    return out


def _match(p, g):
    same_pct = abs(p[0] - g[0]) < 1e-6
    overlap = len(p[1] & g[1]) / max(1, min(len(p[1]), len(g[1])))
    dose_ok = bool(p[2] & g[2]) or (not g[2] and not p[2])
    return same_pct and overlap >= 0.5 and dose_ok


def prf(answer, gold_text):
    """Returns (precision, recall, f1, n_pred, n_gold) or None when gold has no pesticide."""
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


def summary(rows):
    """rows: list of prf() results (None skipped). Mean P, R, F1 over questions with a pesticide."""
    ok = [r for r in rows if r is not None]
    if not ok:
        return {"questions": 0}
    n = len(ok)
    return {"questions": n, "skipped_no_pesticide": len(rows) - n,
            "P@10": round(sum(r[0] for r in ok) / n, 4), "R@10": round(sum(r[1] for r in ok) / n, 4),
            "F1@10": round(sum(r[2] for r in ok) / n, 4)}
