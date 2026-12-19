@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo ================================================================
echo  V2 step 2 of 5: English pest-name and pesticide-name glossaries (Groq + Gemini, internet, 20-40 min)
echo  If the free Groq daily limit is used up, it waits 20 minutes and tries again by itself.
echo  Keep the PC on. To stop: close this window (progress is saved).
echo ================================================================
set TRY=0
:loop
set /a TRY+=1
echo.
echo ---- Round %TRY% (started %date% %time%) ----
.venv\Scripts\python v2\s1_make_glossary.py
if not %errorlevel%==0 goto wait
echo.
echo Pesticide names (Groq + Gemini, only names where both agree are used)...
.venv\Scripts\python v2\s1b_make_pesticide_glossary.py
if %errorlevel%==0 goto zip
:wait
if %TRY% GEQ 60 goto giveup
echo Not finished yet (Groq limit or network). Waiting 20 minutes, then it continues by itself...
timeout /t 1200 /nobreak >nul
goto loop
:zip
echo.
echo Making the upload file for Kaggle...
.venv\Scripts\python v2\s2a_make_translate_zip.py
if errorlevel 1 ( echo SOMETHING WENT WRONG. Send a screenshot to Claude. & pause & exit /b 1 )
echo.
echo DONE. Next: README_V2.md, Part B (Kaggle translation). Upload kaggle_v2\v2-translate-input.zip
pause
exit /b
:giveup
echo Stopped after 60 rounds. Send a screenshot to Claude.
pause
