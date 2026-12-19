"""Translates the Bangla-script answers of the Bangla lab run into English, so the normal
(name + number) F1@10 matcher can score them. The translator is told NOT to fix anything:
numbers stay as written (Bangla digits -> 0-9), names get their usual English spelling.
Translator: Groq openai/gpt-oss-120b (not the generator model), temperature 0, reasoning low.
Only the 60 shared Bangla questions, setups bn_ours and bn_bge_m3, all 3 models.
Output (resumable cache): results/bangla_answers_en.json   key = "model|method|id"
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C
from openai import OpenAI
from pipeline.rag import clean
from eval.score_final import load_answers

MODEL = "openai/gpt-oss-120b"
PROMPT = ("Translate the following Bangla text into English. Translate faithfully, sentence by sentence. "
          "Do not correct, add, remove or explain anything, even if something looks wrong. "
          "Write every number exactly as it is written (turn Bangla digits into 0-9; keep % signs). "
          "Write pesticide and chemical names in their usual English spelling. "
          "A number followed by ভাগ, গুণ, গুন or বার in a dilution means an N-fold dilution: write it as 'N-fold dilution' "
          "(for example ১০০০-ভাগে -> 1000-fold dilution). Keep record IDs such as [2548_2]. "
          "If a part is already in English, keep it unchanged. Output only the translation.")
OUT = C.RESULTS / "bangla_answers_en_v2.json"   # v1 (11 items) used a prompt without the N-fold rule
MODELS = ["deepseek-r1:14b", "deepseek-r1:7b", "deepseek-r1:1.5b"]


def main():
    global MODEL, OUT, MODELS
    if len(sys.argv) > 1 and sys.argv[1] == "1.5b":     # second worker: the 1.5B answers (mostly English already),
        MODEL, MODELS = "openai/gpt-oss-20b", ["deepseek-r1:1.5b"]          # translator with its own rate limit
        OUT = C.RESULTS / "bangla_answers_en_v2_1.5b.json"
    elif len(sys.argv) > 1 and sys.argv[1] == "big":
        MODELS = ["deepseek-r1:14b", "deepseek-r1:7b"]
    ans = load_answers("lab_generation_bangla")
    shared = sorted(i for (m, me, i) in ans if m == "deepseek-r1:7b" and me == "bn_ours")   # the 60 lab questions
    cache = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    cl = OpenAI(api_key=C.LLM_API_KEY, base_url=C.LLM_BASE_URL, timeout=120, max_retries=0)
    todo = [(m, me, i) for m in MODELS for me in ("bn_ours", "bn_bge_m3") for i in shared
            if (m, me, i) in ans and not cache.get(f"{m}|{me}|{i}", "").strip()
            and clean(ans[(m, me, i)].get("answer") or "").strip()]
    print("to translate:", len(todo), flush=True)
    for n, (m, me, i) in enumerate(todo):
        text = clean(ans[(m, me, i)].get("answer") or "")
        if not text.strip():
            cache[f"{m}|{me}|{i}"] = ""
            continue
        out = ""
        for attempt in range(40):                  # rate limit (429): wait and try again, never give up early
            try:
                r = cl.chat.completions.create(model=MODEL, temperature=0, max_tokens=1200, reasoning_effort="low",
                                               messages=[{"role": "system", "content": PROMPT},
                                                         {"role": "user", "content": text}])
                out = r.choices[0].message.content or ""
                if out.strip():
                    break
            except Exception as e:
                msg = str(e)
                print("  retry:", msg[:120], flush=True)
                if "per day" in msg or "TPD" in msg or "RPD" in msg:
                    print("Groq daily limit reached; run again tomorrow.", flush=True)
                    OUT.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
                    return
                time.sleep(10 if "429" in msg else 5 * (attempt + 1))
        cache[f"{m}|{me}|{i}"] = out
        if n % 10 == 0:
            OUT.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"  {n + 1}/{len(todo)}", flush=True)
    OUT.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    print("done", len(cache), flush=True)


if __name__ == "__main__":
    main()
