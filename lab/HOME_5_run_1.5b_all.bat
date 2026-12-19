@echo off
cd /d "%~dp0.."
echo ================================================================
echo  HOME RUN: the 1.5B model on all 3 question sets (1,332 answers, about 5-6 hours on a GTX 1050 Ti).
echo  Open the Ollama app first. Start it before you sleep and leave the PC on.
echo  Every answer is saved at once. If it stops, double-click this file again: it continues.
echo ================================================================
echo. & echo PART 1 of 3: TAQA English, 1.5B, 3 RAG methods + Direct
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab_run.ps1" -Limit 1000 -Prompts lab\lab_prompts_big.json -Out results\lab_generation_big_home.jsonl -Models "deepseek-r1:1.5b"
echo. & echo PART 2 of 3: TAQA Chinese, 1.5B
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab_run.ps1" -Limit 1000 -Prompts lab\lab_prompts_zh.json -Out results\lab_generation_zh_home.jsonl -Models "deepseek-r1:1.5b"
echo. & echo PART 3 of 3: Bangla questions, 1.5B
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab_run.ps1" -Limit 1000 -Prompts lab\lab_prompts_bangla.json -Out results\lab_generation_bangla_home.jsonl -Models "deepseek-r1:1.5b"
echo. & echo HOME RUN DONE. Tell Claude.
pause
