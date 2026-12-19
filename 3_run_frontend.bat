@echo off
cd /d "%~dp0"
echo Starting the chat page on http://127.0.0.1:7860  (keep this window open)
start "" http://127.0.0.1:7860
.venv\Scripts\python frontend\app.py
pause
