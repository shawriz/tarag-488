"""v2 step 2a (PC, one-off): re-translates the questions that came back EMPTY from the Kaggle run.

The full Kaggle run (Qwen2.5-14B-Instruct-AWQ) left 6 of 2630 questions with no translation ("no JSON in reply"
in all 3 attempts). An empty query cannot be searched, so these few are translated again here with the SAME
prompt, attempts and automatic checks (kaggle_v2/translate_v2.py), from the Chinese question only (no gold record,
no leakage), through Groq gpt-oss-120b. Every redone row keeps "v2_check_failed": true and its model name, so it is
excluded from all passed-only results and is visible in results_v2/translation_stats.json ("models_in_rows").
Output: kaggle_v2/from_kaggle/v2_questions_zfix_empty.jsonl (read after v2_questions.jsonl, so it wins).
Run:  python v2/s2b_fix_empty_questions.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kaggle_v2"))
from common_v2 import GLOSSARY, KAGGLE_V2, read_json, read_jsonl  # noqa: E402
import translate_v2 as T  # noqa: E402

IN = KAGGLE_V2 / "from_kaggle"
OUT = IN / "v2_questions_zfix_empty.jsonl"


def main():
    rows = [r for f in sorted(IN.glob("v2_questions*.jsonl")) if "smoke" not in f.name and f != OUT
            for r in read_jsonl(f)]
    latest = {r["src"]: r for r in rows}
    empty = [(k, r["query_zh"]) for k, r in latest.items() if not str(r.get("query", "")).strip()]
    print(f"{len(empty)} empty questions: {[k for k, _ in empty]}")
    if not empty:
        return
    fixed = T.do_questions(empty, read_json(GLOSSARY), T.Groq())
    with open(OUT, "w", encoding="utf-8") as f:
        for r in fixed:
            r["passed_checks_on_fallback"] = r["passed"]
            r["v2_check_failed"] = True            # not made by the Kaggle model: never counted as passed
            r["passed"] = False
            r["fallback_reason"] = "empty translation from the Kaggle model after 3 attempts"
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(r["src"], "|", r["query_zh"], "->", r["query"], "| problems:", r["problems"])
    still = [r["src"] for r in fixed if not r["query"].strip()]
    print("Saved", OUT, "| still empty:", still)
    if still:
        sys.exit(1)


if __name__ == "__main__":
    main()
