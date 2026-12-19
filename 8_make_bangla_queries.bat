@echo off
cd /d "%~dp0"
echo ============================================================
echo  Stage 1: Bangla questions (BanglaTAQA-300) with automatic checks
echo ============================================================
echo.
echo  Type 8   = quick test with 8 questions (about 2 minutes)
echo  Press Enter only = full run with 300 questions (about 1-2 hours)
echo.
set /p N="How many questions? "
if "%N%"=="" set N=300
.venv\Scripts\python bangla\make_bangla_queries.py %N%
echo.
echo If it stopped because of the daily limit, just run this file again later.
pause
