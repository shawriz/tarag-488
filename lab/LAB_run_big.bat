@echo off
cd /d "%~dp0.."
echo ================================================================
echo  LAB RUN: 14B and 7B (about 10 hours in total, the most important parts first).
echo  Keep this window open. Do NOT log off or shut down the PC.
echo  Every answer is saved at once. Next time, double-click this file again: it continues.
echo  Before the lab closes: Ctrl+C, then upload the 3 files in the results folder.
echo ================================================================
echo. & echo PART 1 of 7: TAQA English, 14B, 3 RAG methods (about 2 h 10 min)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab_run.ps1" -Limit 1000 -Prompts lab\lab_prompts_big.json -Out results\lab_generation_big.jsonl -Models "deepseek-r1:14b" -Methods "naive_rag,time_aware,tarag_official"
echo. & echo PART 2 of 7: TAQA Chinese (original language), 14B (about 1 h 40 min)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab_run.ps1" -Limit 1000 -Prompts lab\lab_prompts_zh.json -Out results\lab_generation_zh.jsonl -Models "deepseek-r1:14b"
echo. & echo PART 3 of 7: Bangla questions, 14B (about 1 h 45 min)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab_run.ps1" -Limit 1000 -Prompts lab\lab_prompts_bangla.json -Out results\lab_generation_bangla.jsonl -Models "deepseek-r1:14b"
echo. & echo PART 4 of 7: TAQA English, 7B, 3 RAG methods (about 1 h 10 min)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab_run.ps1" -Limit 1000 -Prompts lab\lab_prompts_big.json -Out results\lab_generation_big.jsonl -Models "deepseek-r1:7b" -Methods "naive_rag,time_aware,tarag_official"
echo. & echo PART 5 of 7: TAQA Chinese, 7B (about 50 min)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab_run.ps1" -Limit 1000 -Prompts lab\lab_prompts_zh.json -Out results\lab_generation_zh.jsonl -Models "deepseek-r1:7b"
echo. & echo PART 6 of 7: Bangla questions, 7B (about 55 min)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab_run.ps1" -Limit 1000 -Prompts lab\lab_prompts_bangla.json -Out results\lab_generation_bangla.jsonl -Models "deepseek-r1:7b"
echo. & echo PART 7 of 7: TAQA English, Direct prompt, 14B and 7B (about 1 h 25 min)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab_run.ps1" -Limit 1000 -Prompts lab\lab_prompts_big.json -Out results\lab_generation_big.jsonl -Models "deepseek-r1:14b,deepseek-r1:7b" -Methods "direct"
echo. & echo ALL DONE. Upload results\lab_generation_big.jsonl, lab_generation_zh.jsonl, lab_generation_bangla.jsonl to Google Drive.
pause
