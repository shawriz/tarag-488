@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo ================================================================
echo  V2 step 1 of 5: get the Chinese original of every test question
echo  Downloads query_1..4.zh.json (about 15 MB) from the dataset's GitHub page
echo  (github.com/lee-hash1/agri_rag) into data\v2\zh_raw. Needs internet. About 1 minute.
echo ================================================================
.venv\Scripts\python v2\s0_get_chinese_questions.py
if errorlevel 1 (
  echo.
  echo SOMETHING WENT WRONG. Send a screenshot of this window to Claude.
  pause & exit /b 1
)
echo.
echo DONE. Next: V2_2_make_glossary.bat
pause
