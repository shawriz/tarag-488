"""Stage 1: make the Bangla version of TAQA test questions (BanglaTAQA-300), with automatic checks.

What it does, for each English test question:
  1. TRANSLATOR model (gpt-oss-20b, the project LLM) translates it into Bangla.
  2. CHECKER model (a different LLM) translates the Bangla back into English, WITHOUT seeing the original.
  3. Similarity: MiniLM cosine between the original English and the back-translation.
  4. CHECKER judges the Bangla against the original: same meaning? same pest/disease? same time/stage?
  5. Rule checks: the text is Bangla script, and every number in the original is still there.
  If a check fails, it translates once more (with the checker's reason). If it fails again, it is marked failed.

The gold record and reference answer come from TAQA, so no new agricultural answer is created here.
Every prompt and every model reply is saved in bangla/logs/ (needed for the AI appendix of the report).

Run:  .venv\\Scripts\\python bangla\\make_bangla_queries.py          (300 questions, 75 per time category)
      .venv\\Scripts\\python bangla\\make_bangla_queries.py 6        (quick test with 6 questions)
It is resumable: close it any time and run it again, it continues where it stopped.
Output: eval/test_bangla_300.json, bangla/logs/*.jsonl, results/bangla_translation_summary.json
"""
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from pipeline.rag import client, clean

HERE = Path(__file__).parent
LOGS = HERE / "logs"
N_TOTAL = int(sys.argv[1]) if len(sys.argv) > 1 else 300
SEED = 42
SIM_MIN = 0.70             # back-translation must be at least this close to the original (MiniLM cosine)
BANGLA_MIN = 0.70          # at least 70% of the letters must be Bangla script
PAUSE = 2                  # seconds between API calls (free tier rate limit)

TRANSLATOR = C.LLM_MODEL
# A different model family than the translator, so the check is not the same model agreeing with itself.
CHECKER_PREFERENCE = ["qwen/qwen3.8-27b", "qwen/qwen3-32b", "llama-3.3-70b-versatile", "openai/gpt-oss-120b"]

# ---------------- prompts (copied in full into the report appendix) ----------------
TRANSLATE_SYSTEM = """You translate farmers' questions about crop pests and diseases from English into Bangla.

Rules:
1. Write natural Bangla, the way a Bangladeshi farmer would ask the question, in Bangla script.
2. Keep the exact meaning. Do not add or remove information.
3. Pest, disease and crop names: use the common Bangla name if one exists; otherwise write the English name in Bangla letters. Do not write English letters.
4. Keep every month, season, crop stage and time expression with the same meaning.
5. Keep every number. You may write numbers in Bangla digits.
6. Output only the Bangla question, nothing else."""

RETRY_NOTE = """

A previous translation was rejected for this reason: {reason}
Fix this problem in the new translation."""

BACK_SYSTEM = """Translate the Bangla question into English. Keep the exact meaning.
Output only the English question, nothing else."""

JUDGE_SYSTEM = """You check translations of farmers' questions from English into Bangla.
Compare the Bangla translation with the English original and answer with JSON only:
{"same_meaning": true/false, "same_pest_or_disease": true/false, "same_time_or_stage": true/false, "reason": "one short sentence"}
same_time_or_stage is true if the original has no time or stage and the translation adds none."""

JUDGE_USER = """English original: {en}
Bangla translation: {bn}"""


# ---------------- helpers ----------------
class DailyLimit(Exception):
    pass


def log(name, row):
    LOGS.mkdir(exist_ok=True)
    with open(LOGS / name, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def ask(model, system, user, max_tokens, temperature, step, qid):
    extra = {"reasoning_effort": "low"} if "gpt-oss" in model else {}
    if "qwen" in model:
        extra = {"reasoning_effort": "none"}     # plain answer, no hidden thinking
    for attempt in range(5):
        try:
            r = client().chat.completions.create(
                model=model, temperature=temperature, max_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **extra)
            text = clean(r.choices[0].message.content)
            log("prompts_log.jsonl", {"qid": qid, "step": step, "model": model, "system": system,
                                      "user": user, "reply": text})
            time.sleep(PAUSE)
            if text:
                return text
            max_tokens *= 2
        except Exception as e:
            msg = str(e)
            if "per day" in msg.lower() or "(TPD)" in msg or "(RPD)" in msg:
                raise DailyLimit(f"{model}: {msg[:200]}")
            wait = 20 * (attempt + 1)
            print(f"   API error ({type(e).__name__}), waiting {wait}s...")
            time.sleep(wait)
    return ""


def pick_checker():
    import os
    available = {m.id for m in client().models.list().data}
    if TRANSLATOR not in available:
        sys.exit(f"Translator model {TRANSLATOR} is not on Groq any more. Available: {sorted(available)}")
    wanted = os.getenv("CHECKER_MODEL")
    for m in ([wanted] if wanted else []) + CHECKER_PREFERENCE:
        if m in available and m != TRANSLATOR:
            return m
    sys.exit(f"No checker model found. Add CHECKER_MODEL=<name> to .env. Available: {sorted(available)}")


def bangla_ratio(text):
    letters = [ch for ch in text if ch.isalpha()]
    return sum("ঀ" <= ch <= "৿" for ch in letters) / (len(letters) or 1)


BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def numbers(text):
    return set(re.findall(r"\d+(?:\.\d+)?", text.translate(BN_DIGITS)))


def parse_judge(text):
    m = re.search(r"\{.*\}", text, flags=re.S)
    try:
        j = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        j = {}
    keys = ["same_meaning", "same_pest_or_disease", "same_time_or_stage"]
    return {k: bool(j.get(k, False)) for k in keys} | {"reason": str(j.get("reason", "judge reply not readable"))}


_sim_model = None


def similarity(a, b):
    global _sim_model
    if _sim_model is None:
        from pipeline.models import embed_queries
        _sim_model = embed_queries
    v = _sim_model("minilm", [a, b])
    return round(float(v[0] @ v[1]), 4)


def check(q_en, bn, checker, qid):
    back = ask(checker, BACK_SYSTEM, bn, 300, 0.0, "back_translate", qid)
    judge = parse_judge(ask(checker, JUDGE_SYSTEM, JUDGE_USER.format(en=q_en, bn=bn), 300, 0.0, "judge", qid))
    c = {"back_translation": back,
         "similarity": similarity(q_en, back) if back else 0.0,
         "bangla_ratio": round(bangla_ratio(bn), 3),
         "missing_numbers": sorted(numbers(q_en) - numbers(bn)),
         **judge}
    problems = []
    if c["similarity"] < SIM_MIN:
        problems.append(f"back-translation too different (similarity {c['similarity']})")
    if c["bangla_ratio"] < BANGLA_MIN:
        problems.append("too many non-Bangla letters")
    if c["missing_numbers"]:
        problems.append(f"numbers missing: {c['missing_numbers']}")
    for k in ("same_meaning", "same_pest_or_disease", "same_time_or_stage"):
        if not c[k]:
            problems.append(f"checker: {k} = false ({c['reason']})")
    c["passed"] = not problems
    c["problems"] = problems
    return c


def sample():
    test = json.loads((C.ROOT / "eval" / "test_2000.json").read_text(encoding="utf-8"))
    rng = random.Random(SEED)
    per_cat = N_TOTAL // 4
    out = []
    for cat in (1, 2, 3, 4):
        pool = [q for q in test if q["time_category"] == cat]
        out += rng.sample(pool, min(per_cat, len(pool)))
    for i, q in enumerate(out):
        q["qid"] = f"bn{i + 1:03d}"
    return out


def main():
    out_file = C.ROOT / "eval" / f"test_bangla_{N_TOTAL}.json"
    done = {r["qid"]: r for r in json.loads(out_file.read_text(encoding="utf-8"))} if out_file.exists() else {}
    qs = sample()
    print(f"Questions: {len(qs)}  (already done: {len(done)})")
    checker = pick_checker()
    print(f"Translator: {TRANSLATOR}   Checker: {checker}\n")
    try:
        for q in qs:
            if q["qid"] in done:
                continue
            reason, attempts = None, []
            for attempt in (1, 2):
                system = TRANSLATE_SYSTEM + (RETRY_NOTE.format(reason=reason) if reason else "")
                bn = ask(TRANSLATOR, system, q["query"], 600, 0.1, f"translate_{attempt}", q["qid"])
                c = check(q["query"], bn, checker, q["qid"])
                attempts.append({"bangla": bn, **c})
                if c["passed"]:
                    break
                reason = "; ".join(c["problems"])
            best = attempts[-1]
            done[q["qid"]] = {"qid": q["qid"], "query_en": q["query"], "query_bn": best["bangla"],
                              "query_bn_to_en": best["back_translation"], "gold": q["gold"],
                              "time_category": q["time_category"], "reference_answer": q["reference_answer"],
                              "passed": best["passed"], "attempts": len(attempts),
                              "checks": {k: v for k, v in best.items() if k not in ("bangla", "back_translation")},
                              "translator": TRANSLATOR, "checker": checker}
            mark = "PASS" if best["passed"] else "FAIL"
            print(f"{q['qid']} {mark} (try {len(attempts)})  {best['bangla'][:70]}")
            out_file.write_text(json.dumps(list(done.values()), ensure_ascii=False, indent=1), encoding="utf-8")
    except DailyLimit as e:
        print(f"\nThe free daily limit of Groq is used up ({e}).")
        print("Your progress is saved. Run the same .bat file again later (tomorrow), it continues from here.")
        return
    rows = list(done.values())
    summary = {"questions": len(rows), "passed": sum(r["passed"] for r in rows),
               "passed_first_try": sum(r["passed"] and r["attempts"] == 1 for r in rows),
               "failed": sum(not r["passed"] for r in rows),
               "passed_by_time_category": {c: sum(r["passed"] for r in rows if r["time_category"] == c)
                                           for c in (1, 2, 3, 4)},
               "translator": TRANSLATOR, "checker": checker, "similarity_min": SIM_MIN,
               "human_check": "none yet (fill in if a team member checks a sample)"}
    (C.RESULTS / f"bangla_translation_summary_{N_TOTAL}.json").write_text(json.dumps(summary, indent=1))
    print("\nDONE:", json.dumps(summary, indent=1))
    print(f"Saved: {out_file}")


if __name__ == "__main__":
    main()
