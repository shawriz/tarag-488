@echo off
cd /d "%~dp0.."
echo Home run: DeepSeek-R1 1.5B on all 20 questions x 3 methods (about 20 minutes).
echo Answers go into results\lab_generation.jsonl, so the lab run will skip 1.5B and only do 7B and 14B.
echo You can stop with Ctrl+C and run this file again later: it continues where it stopped.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab_run.ps1" -Models deepseek-r1:1.5b
pause
