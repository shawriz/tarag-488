"""F2: a FRESH Bangla -> English translation of every Bangla question, by a third model.

Why: setting F used the checker's back-translation, and the same back-translation was used to filter the
questions (similarity >= 0.70). So F could look better than it really is. Here a model that took no part
in making or filtering the dataset (gpt-oss-120b) translates the Bangla again, for all 300 questions.

Run:  .venv\\Scripts\\python bangla\\translate_fresh.py          (resumable, about 10-20 minutes)
Output: eval/test_bangla_300_fresh_en.json  ({qid: english text}), prompts added to bangla/logs/prompts_log.jsonl
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from pipeline.rag import client, clean

N = sys.argv[1] if len(sys.argv) > 1 else "300"
MODEL = "openai/gpt-oss-120b"
LOGS = Path(__file__).parent / "logs"

FRESH_SYSTEM = """Translate the Bangla question into English. Keep the exact meaning.
Output only the English question, nothing else."""


def ask(text, qid):
    for attempt in range(5):
        try:
            r = client().chat.completions.create(
                model=MODEL, temperature=0.0, max_tokens=600, reasoning_effort="low",
                messages=[{"role": "system", "content": FRESH_SYSTEM}, {"role": "user", "content": text}])
            out = clean(r.choices[0].message.content)
            LOGS.mkdir(exist_ok=True)
            with open(LOGS / "prompts_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"qid": qid, "step": "fresh_translate_F2", "model": MODEL, "system": FRESH_SYSTEM,
                                    "user": text, "reply": out}, ensure_ascii=False) + "\n")
            time.sleep(2)
            if out:
                return out
        except Exception as e:
            msg = str(e)
            if "per day" in msg.lower() or "(TPD)" in msg or "(RPD)" in msg:
                print("\nThe free daily limit of Groq is used up. Progress is saved; run again later.")
                sys.exit(1)
            wait = 20 * (attempt + 1)
            print(f"   API error ({type(e).__name__}), waiting {wait}s...")
            time.sleep(wait)
    return ""


def main():
    rows = json.loads((C.ROOT / "eval" / f"test_bangla_{N}.json").read_text(encoding="utf-8"))
    out_file = C.ROOT / "eval" / f"test_bangla_{N}_fresh_en.json"
    done = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}
    todo = [r for r in rows if not done.get(r["qid"])]
    print(f"F2 fresh translation with {MODEL}: {len(rows)} questions, {len(todo)} left")
    for r in todo:
        done[r["qid"]] = ask(r["query_bn"], r["qid"])
        print(r["qid"], done[r["qid"]][:90])
        out_file.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Fresh translations ready:", out_file)


if __name__ == "__main__":
    main()
