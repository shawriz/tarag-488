@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo ================================================================
echo  FINAL v2: add the Kaggle answers, score them, make the report files. About 2 minutes.
echo  Before this: put lab_generation_v2_kaggle.jsonl (Kaggle Output) into  kaggle_v2\from_kaggle
echo ================================================================
if not exist "kaggle_v2\from_kaggle\lab_generation_v2_kaggle*.jsonl" (
  echo.
  echo NOT FOUND: kaggle_v2\from_kaggle\lab_generation_v2_kaggle.jsonl
  echo Download it from the Kaggle notebook ^(Output tab^) and put it in that folder, then run this again.
  pause & exit /b 1
)
.venv\Scripts\python -c "import matplotlib" 2>nul || .venv\Scripts\pip install -q matplotlib
echo. & echo [1/4] Merge the Kaggle answers (a backup of the old answer file is made first)
.venv\Scripts\python kaggle_v2\merge_kaggle_v2.py
if errorlevel 1 goto fail
if not exist "results_v2\translation_quality.json" (
  echo. & echo [extra] Finish the translation judge check ^(Groq; it stopped at the daily limit on 14 Dec^)
  .venv\Scripts\python v2\s2c_judge_quality.py
  if errorlevel 1 echo     Groq is still at its limit: skipped. The report is made without the judge table. Run FINAL_V2.bat again tomorrow to add it.
)
echo. & echo [2/4] Score: F1@10 (f1_pesticide) + number-only F1 (f1_numbers), paired bootstrap 95%% CI vs Naive RAG
.venv\Scripts\python v2\s5_v2_results.py > results_v2\final_v2_log.txt 2>&1
if errorlevel 1 ( type results_v2\final_v2_log.txt & goto fail )
echo     written: results_v2\v2_results.md and results_v2\v2_results.json
echo. & echo [3/4] Figures for results_v2\figures
.venv\Scripts\python v2\s5b_figures.py
if errorlevel 1 goto fail
echo. & echo [4/4] Report files for Overleaf
.venv\Scripts\python v2\s6_report_v2.py
if errorlevel 1 goto fail
echo.
echo ================================================================
echo  DONE.
echo  Results:      results_v2\v2_results.md
echo  For Overleaf: results_v2\report_v2\  (read README_REPORT_V2.txt there)
echo ================================================================
if not defined V2_NO_OPEN start "" "results_v2\report_v2"
pause
exit /b
:fail
echo.
echo SOMETHING WENT WRONG. Read the message above (also in results_v2\final_v2_log.txt).
pause
exit /b 1
