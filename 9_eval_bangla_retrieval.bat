@echo off
cd /d "%~dp0"
echo ============================================================
echo  Stage 1 result: English vs Bangla questions on the same records
echo ============================================================
echo.
echo  Type 8   = use the quick-test file (test_bangla_8.json)
echo  Press Enter only = use the full file (test_bangla_300.json)
echo.
set /p N="Which file? "
if "%N%"=="" set N=300
echo.
echo Step 1 of 2: fresh English translation by a third model (F2). Skips the ones already done.
.venv\Scripts\python bangla\translate_fresh.py %N%
echo.
echo Step 2 of 2: retrieval results for all settings.
echo The first time, multilingual-E5 is downloaded and all chunks are encoded (about 10-15 minutes).
.venv\Scripts\python bangla\eval_bangla_retrieval.py %N%
pause
