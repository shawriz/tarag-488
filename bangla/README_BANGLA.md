# Bangla extension, Stage 1 (BanglaTAQA-300)

Same TAQA records and same gold answers. Only the questions are in Bangla.

## Steps (double-click, in this order)

1. `8_make_bangla_queries.bat`
   - First time: type `8` and press Enter. This is a 2-minute test.
   - Then run it again and just press Enter. This is the full run with 300 questions, about 1 hour.
   - If the window says the daily limit is used up, close it and run the same file again later. It continues from where it stopped.
2. `9_eval_bangla_retrieval.bat`, press Enter. A few minutes.

## What you get

- `eval/test_bangla_300.json`: the Bangla questions, with all check results for each question.
- `results/bangla_translation_summary_300.json`: how many passed the checks.
- `results/bangla_retrieval.json`: the result table, settings A to F.
- `bangla/logs/prompts_log.jsonl`: every prompt and every model reply, for the AI appendix.

## How the checks work (write it like this in the report)

Translator: gpt-oss-20b. Checker: a different model (Qwen). For each question:
1. The checker translates the Bangla back into English without seeing the original.
2. The MiniLM similarity between the original and the back-translation must be at least 0.70.
3. The checker judges: same meaning, same pest or disease, same time or stage.
4. Rule checks: Bangla script, and no number is lost.

A question that fails gets one retry. If it still fails, it is not used.
No human check was done unless a team member adds one. If someone reads 20 random items, write that in the summary file.
