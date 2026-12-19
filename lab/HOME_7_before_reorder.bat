@echo off
cd /d "%~dp0.."
echo ================================================================
echo  HOME RUN: Bangla questions with the NEW prompt (pesticide names and numbers stay in English).
echo  60 questions x 2 setups x 3 models = 360 answers. Order: 1.5B, 7B, 14B.
echo  This takes many hours (7B and 14B run mostly on the CPU). Start it at night and leave the PC on.
echo  Every answer is saved at once. If it stops, double-click this file again: it continues.
echo ================================================================
echo. & echo PART 1 of 4: 1.5B (about 25 min)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab_run.ps1" -Limit 1000 -Timeout 2400 -Prompts lab\lab_prompts_bangla_v2.json -Out results\lab_generation_bangla_v2_home.jsonl -Models "deepseek-r1:1.5b"
echo. & echo PART 2 of 4: 7B (about 3 hours)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab_run.ps1" -Limit 1000 -Timeout 2400 -Prompts lab\lab_prompts_bangla_v2.json -Out results\lab_generation_bangla_v2_home.jsonl -Models "deepseek-r1:7b"
echo. & echo PART 3 of 4: 14B, Bangla question with the same records as English (about 5 hours)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab_run.ps1" -Limit 1000 -Timeout 2400 -Prompts lab\lab_prompts_bangla_v2.json -Out results\lab_generation_bangla_v2_home.jsonl -Models "deepseek-r1:14b" -Methods "bn_ours_v2"
echo. & echo PART 4 of 4: 14B, Bangla question with BGE-M3 Bangla search (about 5 hours)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab_run.ps1" -Limit 1000 -Timeout 2400 -Prompts lab\lab_prompts_bangla_v2.json -Out results\lab_generation_bangla_v2_home.jsonl -Models "deepseek-r1:14b" -Methods "bn_bge_m3_v2"
echo. & echo ALL DONE. Tell Claude: "Bangla v2 done".
pause
