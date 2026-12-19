@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo ================================================================
echo  V2 step 4 of 5: rebuild chunks, embeddings and indexes on the v2 records, run the official
echo  TARAG retriever (Groq + BGE-M3), evaluate retrieval v1 vs v2, and make the Kaggle prompts.
echo  First time it downloads MiniLM, BGE-small (about 0.2 GB) and BGE-M3 (about 2.3 GB).
echo  About 30-60 minutes. You can leave the PC.
echo ================================================================
echo. & echo [1/4] Rebuild (same settings as v1)
.venv\Scripts\python -c "import jieba" 2>nul || .venv\Scripts\pip install -q jieba
.venv\Scripts\python v2\s3a_rebuild_v2.py
if errorlevel 1 goto fail
echo. & echo [2/4] Official TARAG retriever on the 160 lab questions
set TRY=0
:off
set /a TRY+=1
.venv\Scripts\python v2\s3b_official_v2.py
if %errorlevel%==0 goto eval
if %errorlevel%==2 if %TRY% LSS 30 ( echo Groq limit. Waiting 20 minutes... & timeout /t 1200 /nobreak >nul & goto off )
goto fail
:eval
echo. & echo [3/4] Retrieval on v2 (test 2000 + 160 lab questions)
.venv\Scripts\python v2\s3c_retrieval_v2.py
if errorlevel 1 goto fail
echo. & echo [4/4] Prompts for Kaggle
.venv\Scripts\python v2\s4_make_prompts_v2.py
if errorlevel 1 goto fail
echo.
echo DONE. Results: results_v2\retrieval_v2.md
echo Next: README_V2.md, Part D (Kaggle generation). Upload kaggle_v2\v2-generation-input.zip
pause
exit /b
:fail
echo.
echo SOMETHING WENT WRONG. Send a screenshot of this window to Claude.
pause
exit /b 1
