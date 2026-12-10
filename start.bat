@echo off
REM Right-click -> "Run as administrator" (needed for GPU power limit + CPU temps)
cd /d %~dp0
pip install -q fastapi uvicorn httpx psutil nvidia-ml-py
python llama_guard.py
pause
