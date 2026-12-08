@echo off
title Python Project Setup
cd /d "%~dp0"

echo ================================
echo       PROJECT SETUP
echo ================================

echo.
echo [1/4] Creating virtual environment...
if not exist ".venv" (
    python -m venv .venv
    if errorlevel 1 goto error
)

echo.
echo [2/4] Installing dependencies...
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install streamlit scikit-learn joblib pandas
if errorlevel 1 goto error

echo.
echo [3/4] Preparing dataset...
.venv\Scripts\python.exe src\prepare_dataset.py
if errorlevel 1 goto error

echo.
echo [4/4] Training model...
.venv\Scripts\python.exe src\train_model.py
if errorlevel 1 goto error

echo.
echo ================================
echo       SETUP COMPLETE!
echo ================================
pause
exit /b 0

:error
echo.
echo SETUP FAILED! Check the errors above.
pause
exit /b 1

