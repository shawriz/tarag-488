"""Chinese version of the paper-style F1@10 matcher (pesticide + dosage), for answers to Chinese questions
over the Chinese TAQA records. Same rule as eval/f1_pesticide.py:
  item = (strength %, product name, dose numbers), e.g. "50%多菌灵可湿性粉剂500倍液" -> (50, 多菌灵, {500});
  a predicted item is correct if a gold item has the same strength %, shares at least half of the
  name characters, and shares at least one dose number.
"""
import re

FORMS = r"可湿性|乳油|悬浮|水剂|颗粒|粉剂|烟剂|水分散|可溶|乳剂|胶悬|微乳|水乳|晶体|干悬浮|油剂|种衣|微粒|母液|原药|片剂|AS|EC|WP|SC|WG|DT"
ITEM = re.compile(rf"(\d+(?:\.\d+)?)\s*[%％]\s*(?:的)?([一-鿿A-Za-z·（）()\-]{{1,20}}?)"
                  rf"(?=\s*(?:{FORMS}|\d|每|加|对水|兑水|，|,|、|或|；|;|。|浸|喷|灌|拌|\s|$))")
NUM = r"\d[\d ,]*(?:\.\d+)?"
DOSE = re.compile(rf"({NUM})(?:\s*[～~\-–—至到]\s*({NUM}))?\s*(?:倍|克|g|毫升|ml|mL|千克|kg|公斤)")
NOT_NAME = re.compile(r"^(?:的|以上|左右|以下|时|期间)")


def _num(s):
    return float(s.replace(",", "").replace(" ", ""))


def _doses(window):
    out = set()
    for d in DOSE.finditer(window):
        out.add(_num(d.group(1)))
        if d.group(2):
            out.add(_num(d.group(2)))
    return out


def normalize(text):
    text = str(text or "")
    text = text.replace("％", "%").replace("　", " ")
    return re.sub(r"[*_`【】\[\]]", " ", text)


def items(text):
    text = normalize(text)
    found = [m for m in ITEM.finditer(text) if not NOT_NAME.match(m.group(2))]
    out = []
    for j, m in enumerate(found):
        end = found[j + 1].start() if j + 1 < len(found) else len(text)
        doses = _doses(text[m.end():min(end, m.end() + 40)])
        if not doses:
            start = found[j - 1].end() if j else 0
            doses = _doses(text[max(start, m.start() - 25):m.start()])
        name = set(re.sub(r"[（）()·\-\s]", "", m.group(2)))
        if name:
            out.append((float(m.group(1)), name, doses))
    return out


def _match(p, g):
    same_pct = abs(p[0] - g[0]) < 1e-6
    overlap = len(p[1] & g[1]) / max(1, min(len(p[1]), len(g[1])))
    dose_ok = bool(p[2] & g[2]) or (not g[2] and not p[2])
    return same_pct and overlap >= 0.5 and dose_ok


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
