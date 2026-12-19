@echo off
cd /d "%~dp0"
echo Re-running the full pipeline and all retrieval evaluations (about 20-30 minutes on CPU)...
.venv\Scripts\python pipeline\prepare_data.py
.venv\Scripts\python pipeline\embed.py
.venv\Scripts\python pipeline\build_indexes.py
.venv\Scripts\python eval\make_query_sets.py
.venv\Scripts\python eval\eval_indexes.py
.venv\Scripts\python eval\tune_time_aware.py
.venv\Scripts\python eval\eval_retrieval.py
pause
