@echo off
cd /d "%~dp0.."
where ollama >nul 2>nul || (echo Ollama is not installed. Install it from https://ollama.com/download first. & pause & exit /b)
echo Downloading DeepSeek-R1 1.5B, 7B and 14B (about 16 GB). You can leave the PC, it runs alone.
ollama pull deepseek-r1:1.5b
ollama pull deepseek-r1:7b
ollama pull deepseek-r1:14b
echo.
ollama list
echo Done. The models are in %USERPROFILE%\.ollama\models
pause
