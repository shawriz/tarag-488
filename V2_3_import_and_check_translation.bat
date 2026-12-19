@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo ================================================================
echo  V2 step 3 of 5: bring the Kaggle translation into the project, then check 50 records +
echo  50 questions with a judge model (Groq). Needs internet. About 10-20 minutes.
echo  Before this: put v2_records.jsonl, v2_questions.jsonl, translate_stats.json and run_info.json
echo  from Kaggle into the folder kaggle_v2\from_kaggle
echo ================================================================
.venv\Scripts\python v2\s2_import_translations.py
if errorlevel 1 ( echo. & echo STOPPED. Read the message above, or send a screenshot to Claude. & pause & exit /b 1 )
set TRY=0
:judge
set /a TRY+=1
.venv\Scripts\python v2\s2c_judge_quality.py
if %errorlevel%==0 goto done
if %TRY% GEQ 30 goto done
echo Groq limit reached. Waiting 20 minutes, then it continues by itself...
timeout /t 1200 /nobreak >nul
goto judge
:done
echo.
echo DONE. Results: results_v2\translation_stats.json and results_v2\translation_quality.json
echo Next: V2_4_rebuild_and_eval_retrieval.bat
pause
