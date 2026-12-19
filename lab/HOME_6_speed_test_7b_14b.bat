@echo off
cd /d "%~dp0.."
echo SPEED TEST: new Bangla prompt, 1 question, 7B then 14B (about 5-15 minutes).
echo Open the Ollama app first. Close other heavy programs.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab_run.ps1" -Limit 1 -Timeout 2400 -Prompts lab\lab_prompts_bangla_v2.json -Out results\smoke_bangla_v2.jsonl -Models "deepseek-r1:7b,deepseek-r1:14b" -Methods "bn_ours_v2"
echo. & echo Look at the seconds on each line and send a screenshot to Claude.
pause
