@echo off
cd /d "%~dp0.."
echo Quick check of the BIG run script with the 1.5B model (about 3 minutes).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab_run.ps1" -Limit 1 -Prompts lab\lab_prompts_big.json -Out results\smoke_big.jsonl -Models "deepseek-r1:1.5b"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab_run.ps1" -Limit 1 -Prompts lab\lab_prompts_zh.json -Out results\smoke_big.jsonl -Models "deepseek-r1:1.5b"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab_run.ps1" -Limit 1 -Prompts lab\lab_prompts_bangla.json -Out results\smoke_big.jsonl -Models "deepseek-r1:1.5b"
echo. & echo If you see 9 answer lines and no red text, the scripts work.
pause
