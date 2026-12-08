@echo off
title Python Project
cd /d "%~dp0"

if not exist ".venv\Scripts\streamlit.exe" (
    echo Virtual environment not found or dependencies missing.
    echo Please run setup.bat first.
    pause
    exit /b 1
)

.venv\Scripts\streamlit.exe run src\streamlit_ui.py

pause

