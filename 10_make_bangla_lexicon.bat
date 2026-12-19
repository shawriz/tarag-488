@echo off
cd /d "%~dp0"
echo ================================================================
echo  Makes the Bangla pest-name list for the chat page (Bangla search + suggestions).
echo  Needs internet (Groq). You can go to sleep: when the free Groq limit is used up,
echo  it waits 20 minutes and starts again by itself, until everything is done.
echo  Keep the PC on (no sleep). To stop it: close this window.
echo ================================================================
set TRY=0
:loop
set /a TRY+=1
echo.
echo ---- Round %TRY% (started %date% %time%) ----
.venv\Scripts\python bangla\make_pest_lexicon.py
if %errorlevel%==0 goto done
if %TRY% GEQ 60 goto giveup
echo.
echo Not finished yet (Groq limit or a network problem). Waiting 20 minutes, then it continues by itself...
timeout /t 1200 /nobreak >nul
goto loop
:done
echo.
echo ================================================================
echo  ALL DONE. Tell Claude: "lexicon done".
echo ================================================================
pause
exit /b
:giveup
echo.
echo Stopped after 60 rounds (about 20 hours). Tell Claude and send a screenshot.
pause
