@echo off
cd /d "%~dp0"
echo Running RAG vs LLM-only on 20 questions with Groq (2-4 minutes)...
.venv\Scripts\python eval\compare_llm.py
pause
