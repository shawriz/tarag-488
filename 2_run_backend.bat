@echo off
cd /d "%~dp0"
echo Starting the FastAPI backend on http://127.0.0.1:8000  (keep this window open)
.venv\Scripts\python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause
