@echo off
cd /d "%~dp0.."
echo Running DeepSeek-R1 1.5B, 7B, 14B on 20 questions x 3 methods. Keep this window open.
echo You can stop with Ctrl+C and run this file again later: it continues where it stopped.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab_run.ps1"
pause
