@echo off
cd /d "%~dp0.."
echo Merging Kaggle answers into the home Bangla v2 file...
.venv\Scripts\python kaggle\merge_kaggle.py
pause
