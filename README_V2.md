# v2 English experiment: does a consistent translation close the English vs Chinese gap?

Our English TAQA is the dataset authors' machine translation (Google + Microsoft) of the Chinese original.
Questions and records were translated separately, so one pest often has two English names. v2 = a new
English translation made from the Chinese with ONE fixed name per pest and pesticide (a glossary), then the SAME
pipeline, SAME settings and SAME question ids as v1. Nothing old is changed: all new files are in `data/v2/`,
`artifacts_v2/`, `results_v2/`, `kaggle_v2/`, `v2/` and the `V2_*.bat` / `FINAL_V2.bat` files.

## Where you are (14 Dec 2026)

Already done (by Claude, nothing to do):
- Part A: Chinese questions, pest and pesticide glossaries.
- Part B: translation on Kaggle (Qwen2.5-14B-Instruct-AWQ, full run, 203 minutes).
  Records 6042/6042 (95.0% passed all automatic checks, 301 flagged `v2_check_failed`),
  questions 2630/2630 (96.8% passed, 85 flagged). 6 questions came back empty from Kaggle; they were translated
  again with the same prompt and checks by Groq gpt-oss-120b (`v2/s2b_fix_empty_questions.py`) and stay flagged,
  so they are left out of every passed-only number. Pesticide list `pesticide_glossary_v2.json`: 752 names
  (123 Groq+Gemini agreed, 629 Qwen).
- Part C: import, judge check (171 of 200 items judged on 14 Dec, then Groq's daily limit was reached; `FINAL_V2.bat` finishes the last items by itself and writes `results_v2/translation_quality.json`; if Groq is still at its limit it skips this without error, and you can simply run `FINAL_V2.bat` again later), rebuild of chunks / embeddings / FAISS,
  official TARAG retriever, retrieval v1 vs v2 (`results_v2/retrieval_v2.md`), Kaggle prompts and
  `kaggle_v2\v2-generation-input.zip`.

  Retrieval on test 2000 (R@1, v1 -> v2): Naive RAG 0.301 -> 0.481, time-aware (ours, MiniLM) 0.496 -> 0.702;
  official TARAG on the 160 lab questions 0.300 -> 0.344.
- `FINAL_V2.bat` was tested on fake answers (full run, 14B-only run, run twice); the fake files were deleted.
- Generation will be scored on 79 of the 80 questions (Direct: 39 of 40). The 80th, T0555, cannot be scored:
  in its gold record (2236_1) the translator merged the list numbers into the percentages ("①75%" became
  "① 175 g/L"), so the unchanged matcher finds no "%" in it. The record is flagged `v2_check_failed` and kept as it
  is (rule: never replaced by v1 text). This is already written in `README_REPORT_V2.txt`; mention it in the report.

UPDATE 14 Dec 2026, evening (done by Claude):
- Kaggle generation finished: 840/840 answers, no empty answers, none cut at the length limit, no duplicates.
  `FINAL_V2.bat` was run: `results_v2/v2_results.md`, the judge (200/200) and `results_v2/report_v2/` are done.
  Steps 1 to 12 below are DONE. Only Part F (Overleaf, steps 13-17) is left.
- The numbers to quote: `results_v2/report_v2/V2_FACTS_FOR_WRITING.txt`.
- `v2/s5_v2_results.py` now also compares 7B (not only 1.5B) with Naive RAG 14B.
- Tables compile with tectonic (`tools_v2\tectonic.exe`) without warnings.
- Online demo package: `deploy\` (steps in `deploy\DEPLOY_STEPS.md`).
- LaTeX report already updated to v2: `results_v2\report_v2\CSE488_Report_LaTeX_v2.zip` (old report backed up in
  `report_latex_before_v2\`). In Overleaf: New Project -> Upload Project -> pick this zip. Part F below is then
  NOT needed. Page check: 6 pages with \showfillertrue (fig_time_category was taken out to fit; the file is still in
  figures\), 5 pages with the yellow boxes.

What was left before that update: steps 1 to 17 below (Kaggle about 4-6 hours, PC 2 minutes, Overleaf 15 minutes).
You do NOT need Claude for any of it.

---

## Part D. Answers on Kaggle (you can close the browser while it runs)

Decisions already taken for you (safe options):
- No smoke test and no interactive ("draft") run: only one **Save & Run All (Commit)** run. The script is the same
  one that already worked for the Bangla v2 run on Kaggle; only the question list changed.
- Ollama is installed fresh (newest version) at the start of the run; DeepSeek-R1 14B first, then 7B, then 1.5B,
  so if anything stops early the most important answers already exist.
- 840 answers = 80 questions x (Naive RAG, Time-aware, Official TARAG) + 40 questions x Direct, for each of the
  3 models. Same 80 / 40 ids as v1 (`eval/lab_4h_subset_ids.json`).

1. Go to kaggle.com and sign in (phone verification is already done; otherwise: your picture -> Settings ->
   Phone verification).
2. Upload the data: **+ Create** (top left) -> **New Dataset** -> drag in the file
   `D:\Downloads\TARAG_Project_488\kaggle_v2\v2-generation-input.zip` -> title `v2-generation-input` ->
   keep it **Private** -> **Create**. Wait until the page says the dataset is ready (1-2 minutes).
   (If a dataset with this name already exists: open it -> **New Version** -> drag in the zip -> **Create**.)
3. Make the notebook: **+ Create** -> **New Notebook**. In the notebook: menu **File** -> **Import Notebook** ->
   choose `D:\Downloads\TARAG_Project_488\kaggle_v2\generate_v2.ipynb` -> **Import**.
4. Right side panel -> **Session options**: **Accelerator** = **GPU T4 x2**, **Internet** = **On**.
   (Do not press the Run buttons in the notebook. That would be a draft run and uses GPU time twice.)
5. Right side panel -> **Input** -> **+ Add Input** -> **Datasets** -> search `v2-generation-input` -> click **+**.
6. Top right: **Save Version** -> choose **Save & Run All (Commit)** -> **Save**.
7. You can close the browser now. Expected time: about 4-6 hours (14B about half of it).
8. Check it later: kaggle.com -> **Your Work** -> the notebook -> the newest version. When it is finished, the
   **Logs** end with `FINISHED. Made ... answers, 0 left.`
9. Click **Output** -> download `lab_generation_v2_kaggle.jsonl`.
   Put it into the folder `D:\Downloads\TARAG_Project_488\kaggle_v2\from_kaggle\`.

If it stopped before the end (log says `11 h reached` or `... left` is not 0): open the notebook in the editor ->
**+ Add Input** -> **Your Work** -> **Notebooks** -> pick this same notebook (its output) -> **+** -> **Save Version**
-> **Save & Run All (Commit)** again. It skips the answers already made and copies them into the new output. Then
download as in step 9 (the new file has all answers; replace the old one in `from_kaggle`).
If the log says `No GPU!`: Session options -> GPU T4 x2, then step 6 again.
If the log says `lab_prompts_v2.json not found`: step 5 was missed.

## Part E. Scores and report files on your PC (2 minutes)

10. Double-click **`FINAL_V2.bat`** in `D:\Downloads\TARAG_Project_488`. It:
    - adds the Kaggle answers to `results_v2\lab_generation_v2.jsonl` (a backup of the old file is made first;
      running it twice does not add anything twice),
    - scores every answer with the same matchers as before (`eval/f1_pesticide.py` F1@10 and `eval/f1_numbers.py`
      number-only F1) against the v2 gold record text,
    - computes the gap of every method vs Naive RAG with a paired bootstrap 95% CI (2,000 resamples),
    - writes `results_v2\v2_results.md` and `.json` (with the old v1 numbers as a reference column and the paper
      Table 4 column), the figures in `results_v2\figures\`, and the report files in `results_v2\report_v2\`.
11. It ends with `DONE.` and opens the folder `results_v2\report_v2`. It checks that all 840 answers are there:
    look at the line `Total .../840`. If it is less than 840, the report is still made, on the questions that have
    all answers, and it says so in `v2_results.md` (`Answers found`); you can finish Kaggle (Part D, "If it stopped")
    and run `FINAL_V2.bat` again.
12. Open `results_v2\v2_results.md` (right-click -> Open with -> Notepad, or drag it into VS Code / a browser) to
    read all numbers.

## Part F. Put the new tables and figures into Overleaf (15 minutes)

`results_v2\report_v2\README_REPORT_V2.txt` says which file replaces which table / figure. In short:

13. Open your report project on overleaf.com. Click the **Upload** icon (top left, above the file list) and upload
    `fig_retrieval_v2.pdf` and `fig_gen_english_v2.pdf` from `results_v2\report_v2\`.
14. Find the old English retrieval figure in your .tex (search with Ctrl+F for `\includegraphics`) and change the
    file name inside `{...}` to `fig_retrieval_v2.pdf`. Do the same for the English generation figure with
    `fig_gen_english_v2.pdf`.
15. Open `results_v2\report_v2\tables_v2.tex` in Notepad. Copy the block from `\begin{table}` to `\end{table}`
    with `\label{tab:retrieval_v2}` and paste it over the old English retrieval table in Overleaf. Do the same with
    `tab:gen_english_v2` for the old English generation table. (Keep your old `\label{...}` if other text refers
    to it with `\ref{...}`, or change those `\ref` to the new label.)
16. If Overleaf shows an error about `\toprule` or `\midrule`: add `\usepackage{booktabs}` next to the other
    `\usepackage` lines at the top of the main .tex file.
17. Click **Recompile**. Update the sentences in the text that quote numbers (use `v2_results.md`), and keep the
    caveats from `README_REPORT_V2.txt` ("SENTENCES TO KEEP").

---

## Earlier parts (done; only needed if you ever redo them)
- Part A: `V2_1_get_chinese_questions.bat`, `V2_2_make_glossary.bat` (makes `kaggle_v2\v2-translate-input.zip`).
- Part B: Kaggle dataset `v2-translate-input` + notebook `kaggle_v2\translate_v2.ipynb` (GPU T4 x2, Internet On,
  Save & Run All (Commit)); download the Output `.jsonl` / `.json` files into `kaggle_v2\from_kaggle\`.
- Part C: `python v2\s2b_fix_empty_questions.py` (only if some questions are empty), then
  `V2_3_import_and_check_translation.bat` and `V2_4_rebuild_and_eval_retrieval.bat`.
- The old `V2_5_merge_and_score.bat` still works, but `FINAL_V2.bat` does the same plus the report files.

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
| `v2/s2b_fix_empty_questions.py`, `v2/s2_import_translations.py`, `v2/s2c_judge_quality.py` | re-translate empty questions, import, judge check |
| `v2/s3a_rebuild_v2.py`, `v2/s3b_official_v2.py`, `v2/s3c_retrieval_v2.py` | rebuild + retrieval |
| `v2/s4_make_prompts_v2.py`, `kaggle_v2/kaggle_run_v2.py` (+ `.ipynb`), `kaggle_v2/merge_kaggle_v2.py` | generation |
| `v2/s5_v2_results.py`, `v2/s5b_figures.py`, `v2/s6_report_v2.py` | final report `results_v2/v2_results.md`, figures, Overleaf files in `results_v2/report_v2/` |
| `FINAL_V2.bat` | merge Kaggle answers + all of the above in one click |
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
