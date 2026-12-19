# v2 English experiment: does a consistent translation close the English vs Chinese gap?

Our English TAQA is the dataset authors' machine translation (Google + Microsoft) of the Chinese original.
Questions and records were translated separately, so one pest often has two English names. v2 = a new
English translation made from the Chinese with ONE fixed name per pest (a glossary), then the SAME pipeline,
SAME settings and SAME question ids as v1. Nothing old is changed: all new files are in `data/v2/`,
`artifacts_v2/`, `results_v2/`, `kaggle_v2/`, `v2/` and the `V2_*.bat` files.

Total time: about 1 hour on the PC (measured: glossary 18 min, rebuild 7 min, official retriever 1-6 min, retrieval evaluation 5 min) + about 2-3 hours (translation) and about 4-5 hours (answers) on Kaggle,
where you can close the browser.

---

## Part A. On your PC (about 30 minutes)

1. Double-click **`V2_1_get_chinese_questions.bat`**. It downloads the 4 Chinese question files (about 15 MB)
   from the dataset's GitHub page and finds the Chinese original of all our test questions.
   It must end with `All checks passed`. Then press any key.
2. Double-click **`V2_2_make_glossary.bat`**. It makes the English pest-name list (Groq) and the pesticide-name list (Groq + Gemini; only names where both agree are used), 20-40 minutes.
   If Groq's free daily limit runs out it waits 20 minutes and continues by itself. It ends with
   `Upload this file to Kaggle as a dataset: ...\kaggle_v2\v2-translate-input.zip`.

## Part B. Translation on Kaggle (first a 25-40 minute test, then the full run)

One-time Kaggle setup:

3. Go to kaggle.com and sign in. Click your picture (top right) -> **Settings** -> **Phone verification**
   and verify your phone. Without this, GPU and Internet stay switched off.

Upload the data (the zip changed on 14 Dec: it now also has the pesticide names):

4. If you already made the dataset `v2-translate-input`: open it on kaggle.com -> **New Version** (top right)
   -> drag in the new `kaggle_v2\v2-translate-input.zip` -> **Create**. If not: **+ Create** -> **New Dataset**
   -> drag in the zip -> title `v2-translate-input` -> Private -> **Create**. Wait until it says it is ready.

Smoke test (30 records + 30 questions to read, plus one timed batch of 400 + 400 for a real time estimate):

5. **+ Create** -> **New Notebook** -> **File** -> **Import Notebook** -> `kaggle_v2\translate_v2_SMOKE.ipynb`
   -> **Import**. (Make a NEW notebook; do not reuse the old 5-item one.)
6. Right side panel -> **Session options**: **Accelerator** = **GPU T4 x2**, **Internet** = **On**.
7. Right side panel -> **Input** -> **+ Add Input** -> **Datasets** -> `v2-translate-input` -> **+**.
8. Kaggle Secrets: **not needed** (no API key is used on Kaggle). (If you ever need one: **Add-ons** ->
   **Secrets** -> **Add a new secret**, paste the key, tick the box. Never paste a key into a cell.)
9. Top right: **Save Version** -> **Save & Run All (Commit)** -> **Save**. You may close the browser.
10. After 25-40 minutes: **Your Work** -> the notebook -> newest version -> **Output**. Download
    `v2_records_smoke.jsonl`, `v2_questions_smoke.jsonl`, `translate_stats_smoke.json`, `run_info_smoke.json`
    into `kaggle_v2\smoke_output\`, and tell Claude. The log line `ESTIMATE FOR THE FULL RUN` says
    `"advice": "one run"` or `"advice": "split into PART 1 and PART 2"`.

Full run (the 14 Dec smoke test said "one run", about 3.3 hours; it starts fresh and does not reuse the smoke output;
its first step completes the pesticide-name list with Qwen, a few minutes):

11. Update the dataset first: open `v2-translate-input` on kaggle.com -> **New Version** -> drag in the newest
    `kaggle_v2\v2-translate-input.zip` -> **Create**. Then make a NEW notebook: **+ Create** -> **New Notebook** ->
    **File** -> **Import Notebook** -> **`kaggle_v2\translate_v2.ipynb`**. Session options: **GPU T4 x2**,
    **Internet On**. **+ Add Input** -> `v2-translate-input`. **Save Version** -> **Save & Run All (Commit)**.
    (Only if a run is ever too long: use `translate_v2_PART1.ipynb`, then `translate_v2_PART2.ipynb` instead.)
12. When a run has finished (log ends with `ALL DONE`): version -> **Output** -> **Download**. Copy its
    `.jsonl` and `.json` files, including `pesticide_glossary_v2.json`, into `kaggle_v2\from_kaggle\`.
13. Only if the log says `NOT FINISHED YET`: open that notebook in the editor, **+ Add Input** -> **Your Work** ->
    **Notebooks** -> pick this same notebook (its output) -> **+**, then Save & Run All (Commit) again. It skips
    what is already translated. Download as in step 12.

## Part C. Back on your PC (about 1 hour, you can leave the PC)

14. Double-click **`V2_3_import_and_check_translation.bat`**. It builds the v2 records and v2 question sets,
    then a judge model (Groq gpt-oss-120b) checks 50 random records and 50 random questions (v1 and v2).
15. Double-click **`V2_4_rebuild_and_eval_retrieval.bat`**. It rebuilds chunks, embeddings and indexes on the
    v2 records, runs the official TARAG retriever, compares retrieval v1 vs v2 and makes the Kaggle prompts.
    The first time it downloads MiniLM, BGE-small (0.2 GB) and BGE-M3 (2.3 GB). It ends with
    `Upload kaggle_v2\v2-generation-input.zip`.

## Part D. Answers on Kaggle (first a 15-minute test, then about 4-5 hours)

16. **+ Create** -> **New Dataset** -> drag in `kaggle_v2\v2-generation-input.zip`, title
    `v2-generation-input` -> **Create**.
17. Smoke test: **+ Create** -> **New Notebook** -> **File** -> **Import Notebook** ->
    `kaggle_v2\generate_v2_SMOKE.ipynb`. Session options: **GPU T4 x2**, **Internet On**.
    **+ Add Input** -> `v2-generation-input`. **Save Version** -> **Save & Run All (Commit)**.
18. After about 20-30 minutes open **Logs**: at the end it prints `TIME ESTIMATE FOR THE FULL RUN`.
    Send Claude a screenshot.
19. Full run: same as step 17 with **`kaggle_v2\generate_v2.ipynb`** (840 answers). Close the browser. It does 14B first,
    then 7B, then 1.5B, so if it stops early the most important answers are already there.
20. When the log says `FINISHED`: version -> **Output** -> download `lab_generation_v2_kaggle.jsonl` and put
    it in `kaggle_v2\from_kaggle\`. (If it stopped at 11 hours: add this notebook's output as input, as in
    step 13, and run again; it skips the answers already made.)

## Part E. Results (1 minute)

21. Double-click **`V2_5_merge_and_score.bat`**. Open `results_v2\v2_results.md` and the PDFs in
    `results_v2\figures\`. Tell Claude "v2 done".

---

## What is the same as v1 (so the comparison is fair)
- Chunking 120 words / 15 overlap (and 80 words), all-MiniLM-L6-v2 and bge-small-en-v1.5, the same HNSW / IVF / PQ
  settings, the same time-aware weights from `results/time_aware_weights.json` (MiniLM 0.4 dense + 0.3 BM25 name
  + 0.1 time vector + 0.2 time keywords; BGE-small keeps its own v1-tuned 0.4 / 0.3 / 0.2 / 0.1). Nothing is re-tuned on v2.
- The same 6,029 records: the 13 duplicates removed in v1 are removed again (`data/processed/duplicate_map.json`),
  so all record ids and gold ids are identical.
- Same question ids: test 2000, dev 600, lab 160, hand-labelled 30 (the hand 30 are dataset questions with a Chinese
  source, so they are translated too; their hand-made gold labels are kept).
- Generation: same Kaggle kit and settings as the Bangla v2 run (DeepSeek-R1 1.5B / 7B / 14B Q4_K_M, think on,
  temperature 0.6, num_predict 2048, num_ctx 8192, top-10 records, same prompt templates), same 80 + 40 ids.
- Scoring: `eval/f1_pesticide.py` and `eval/f1_numbers.py`, unchanged. Each version is scored against its own
  English text of the gold record (as the Chinese run was scored against the Chinese record).

## What is new in v2
- `data/v2/pest_glossary.json`: one English name (and a scientific name when known) per Chinese pest name.
  The scientific names were not checked by an expert.
- Records: disease = the glossary name; time and answer translated by Qwen2.5-14B-Instruct-AWQ (vLLM, temperature 0),
  pesticides as ISO common names, every number kept, "N倍液" = "N-fold dilution".
- Pesticide names: every Chinese pesticide name in the records gets ONE English name, used in every record. 123 names on
  which Groq gpt-oss-120b and Google Gemini gave the same answer (`data/v2/pesticide_glossary.json`) are kept; all other
  names (about 640) are translated once by the same Qwen2.5-14B-Instruct-AWQ as the first step of the Kaggle run
  (temperature 0). The merged list is `pesticide_glossary_v2.json` (Kaggle output; copied to `data/v2/` by V2_3).
  Mixtures are written with a hyphen ("metalaxyl-mancozeb"), because the unchanged F1 matcher cannot read "+" in a name.
  **All pest and pesticide names are LLM-made (Qwen, Groq gpt-oss-120b, Gemini) and were NOT checked by an expert
  (agronomist / plant-protection specialist).** A first single-model run showed real errors (e.g. 辛硫磷 = phoxim
  written as "chlorpyrifos"), so names may be wrong; they are, however, the same in every record and question.
- Questions: translated from the Chinese question only, with the glossary names found in it. The gold record is never
  shown to the translator (no leakage).
- Automatic checks for every item (numbers, %, dilutions, months, pest and pesticide names, no Chinese left). An item that
  fails gets attempt 2 (the problems are shown to the model) and attempt 3 (fresh prompt with the exact required English
  terms). The best attempt is kept. Items that still fail are KEPT with `"v2_check_failed": true` (never dropped, never
  replaced by v1 text); every result is given for all items and again for passed-only items (question and gold record passed).

## Files
| File | What |
|---|---|
| `v2/s0_get_chinese_questions.py` | Chinese original of every test question (by file + position) |
| `v2/s1_make_glossary.py`, `v2/s1b_make_pesticide_glossary.py` | pest-name glossary (Groq); pesticide-name glossary (Groq + Gemini, only agreed names used) |
| `kaggle_v2/translate_v2.py` (+ `.ipynb`) | translation on Kaggle (vLLM) |
| `v2/s2_import_translations.py`, `v2/s2c_judge_quality.py` | import + judge check |
| `v2/s3a_rebuild_v2.py`, `v2/s3b_official_v2.py`, `v2/s3c_retrieval_v2.py` | rebuild + retrieval |
| `v2/s4_make_prompts_v2.py`, `kaggle_v2/kaggle_run_v2.py` (+ `.ipynb`), `kaggle_v2/merge_kaggle_v2.py` | generation |
| `v2/s5_v2_results.py`, `v2/s5b_figures.py` | final report `results_v2/v2_results.md`, figures |
| `results_v2/` | all v2 results |

## If something goes wrong
- Kaggle says no GPU / "Internet is off": phone verification (step 3), then Session options again.
- Kaggle log shows `MODEL LOAD FAILED` for 14B: that is fine, it tries Qwen2.5-7B by itself. The model used is in
  `run_info.json` and must be written in the report.
- `Not complete yet: ... missing` in V2_3: the Kaggle run did not finish; do step 13.
- Groq limit messages: the .bat waits and continues by itself.
- `No module named 'jieba'`: V2_4 installs it by itself (the official TARAG code needs it).

## Known caveat (write it in the report)
v2 is the main experiment; v1 is NOT re-run. The v1 column in `results_v2/v2_results.md` and `results_v2/retrieval_v2.md`
is copied from the old result files. The official TARAG stage re-rank gives many records exactly the same score (133 of
160 top-10 lists have ties), so the order inside a tie depends on the machine: re-running v1 on this PC with identical
inputs reproduced only 29/160 of the stored lab lists. The old official v1 numbers are therefore marked
"lab lists, tie noise possible". Our own methods are stable (within 0.002 when rebuilt on this PC).
Paper Table 4 values (`data/v2/paper_table4.json`) were copied from the slides of the presentation; check them once
against the paper. The paper's setup (hardware, matcher, full TAQA) differs from ours.
