@echo off
cd /d "%~dp0.."
echo Quick test: 1.5B model, 2 questions, 3 methods (about 2 minutes)...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab_run.ps1" -Models deepseek-r1:1.5b -Limit 2 -Out results\smoke_test.jsonl
pause
