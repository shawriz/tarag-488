@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo ================================================================
echo  V2 step 5 of 5: add the Kaggle answers, score v2, make the figures. About 1 minute.
echo  Before this: put lab_generation_v2_kaggle.jsonl from Kaggle into kaggle_v2\from_kaggle
echo ================================================================
.venv\Scripts\python -c "import matplotlib" 2>nul || .venv\Scripts\pip install -q matplotlib
.venv\Scripts\python kaggle_v2\merge_kaggle_v2.py
if errorlevel 1 goto fail
.venv\Scripts\python v2\s5_v2_results.py
if errorlevel 1 goto fail
.venv\Scripts\python v2\s5b_figures.py
if errorlevel 1 goto fail
echo.
echo DONE. Open results_v2\v2_results.md and the PDFs in results_v2\figures
pause
exit /b
:fail
echo SOMETHING WENT WRONG. Send a screenshot of this window to Claude.
pause
exit /b 1
