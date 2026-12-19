@echo off
cd /d "%~dp0"
echo Creating the Python environment (first time takes 5-10 minutes)...
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\pip install -r requirements.txt
echo.
echo Setup finished. Now make the .env file (README step 3).
pause
