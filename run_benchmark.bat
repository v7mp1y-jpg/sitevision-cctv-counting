@echo off
setlocal EnableDelayedExpansion
title SiteVision GPU Benchmark
cd /d "%~dp0"

echo ============================================================
echo  SiteVision GPU Benchmark - one-click setup and run
echo  This window stays open at the end. Nothing to type.
echo ============================================================
echo.

rem ---------- Step 1: find Python ----------
set "PY="
python --version >nul 2>&1 && set "PY=python"
if not defined PY (
    py --version >nul 2>&1 && set "PY=py"
)
if not defined PY (
    echo [1/6] Python not found. Installing Python 3.12 with winget...
    winget install -e --id Python.Python.3.12 --accept-source-agreements --accept-package-agreements
    if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
        set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    )
)
if not defined PY (
    echo.
    echo ERROR: Python still not found.
    echo Install it from https://www.python.org/downloads/
    echo Tick "Add python.exe to PATH", then double-click this file again.
    pause
    exit /b 1
)
echo [1/6] Python found:
"%PY%" --version
echo.

rem ---------- Step 2: virtual environment (outside OneDrive) ----------
set "VENV=%LOCALAPPDATA%\sv-bench-venv"
if not exist "%VENV%\Scripts\python.exe" (
    echo [2/6] Creating virtual environment at %VENV% ...
    "%PY%" -m venv "%VENV%"
) else (
    echo [2/6] Virtual environment already exists. Reusing it.
)
call "%VENV%\Scripts\activate.bat"
echo.

rem ---------- Step 3: install packages ----------
echo [3/6] Installing ultralytics and opencv-python. First run takes a few minutes...
python -m pip install --upgrade pip >nul
python -m pip install ultralytics opencv-python
if errorlevel 1 (
    echo.
    echo ERROR: package install failed. Screenshot this window and send it to Remi.
    pause
    exit /b 1
)
echo.

rem ---------- Step 4: GPU check ----------
echo [4/6] Checking your GPU...
python -c "import torch,sys; ok=torch.cuda.is_available(); print('CUDA available:', ok); print('GPU:', torch.cuda.get_device_name(0) if ok else 'none'); sys.exit(0 if ok else 1)"
if errorlevel 1 (
    echo CUDA build not detected. Installing CUDA torch build...
    python -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu121
    python -c "import torch,sys; ok=torch.cuda.is_available(); print('CUDA available:', ok); print('GPU:', torch.cuda.get_device_name(0) if ok else 'none'); sys.exit(0 if ok else 1)"
)
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 (
    echo.
    echo GPU still not detected. Running the CPU fallback benchmark instead,
    echo so you still get numbers. Screenshot this window for Remi afterwards.
    python -m pip install onnxruntime
    set PYTHONPATH=src
    python -m sitevision.benchmark --source data/kl_street.mp4 --onnx data/yolo11n.onnx --frames 120 --out reports/fps_cpu_fallback.json
    echo.
    type reports\fps_cpu_fallback.json
    echo.
    echo Done. Send Remi this screenshot and reports\fps_cpu_fallback.json
    start "" "%CD%\reports"
    pause
    exit /b 0
)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo.

rem ---------- Step 5: run both benchmarks ----------
set PYTHONPATH=src
echo [5/6] Benchmark 1 of 2: GPU single-pass, 120 frames...
python -m sitevision.benchmark --source data/kl_street.mp4 --device 0 --frames 120 --out reports/fps_gpu_single.json
echo.
echo [5/6] Benchmark 2 of 2: GPU tiled, 60 frames...
python -m sitevision.benchmark --source data/kl_street.mp4 --device 0 --tiled --frames 60 --out reports/fps_gpu_tiled.json
echo.

rem ---------- Step 6: show results ----------
echo [6/6] ============================================================
echo  RESULTS
echo ============================================================
echo.
echo --- Single-pass ---
type reports\fps_gpu_single.json
echo.
echo --- Tiled ---
type reports\fps_gpu_tiled.json
echo.
echo ============================================================
echo  Send Remi a screenshot of this window, or the two files:
echo    reports\fps_gpu_single.json
echo    reports\fps_gpu_tiled.json
echo  The reports folder is opening now.
echo ============================================================
start "" "%CD%\reports"
pause
