@echo off
cd /d "%~dp0"
echo Running the paper retrieval baselines (Contriever, E5, BGE-M3, Qwen3) on your CPU.
echo This takes about 1 hour. You can leave the PC, it runs alone.
.venv\Scripts\python eval\eval_baselines.py
pause
