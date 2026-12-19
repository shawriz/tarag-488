@echo off
cd /d "%~dp0"
echo Step 1: your NVIDIA driver
nvidia-smi --query-gpu=name,driver_version --format=csv
echo.
echo Step 2: installing PyTorch 2.14 with CUDA 12.6 (the last version that supports GTX 10-series cards).
echo This downloads about 2.5 GB. You can leave the PC.
.venv\Scripts\pip install "torch==2.14.*" --index-url https://download.pytorch.org/whl/cu126
echo.
echo Step 3: checking the GPU
.venv\Scripts\python -c "import torch; ok=torch.cuda.is_available(); print('PyTorch', torch.__version__, '| GPU works:', ok, '|', torch.cuda.get_device_name(0) if ok else 'no GPU found')"
echo.
echo If it says "GPU works: True", run 6_run_baselines_home.bat again.
echo If it says False, send a screenshot of this window.
pause
