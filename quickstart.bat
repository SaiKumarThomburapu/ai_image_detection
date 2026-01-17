@echo off
REM Quick Start Script for AI Image Detector & Denormalization Tool (Windows)
REM Run this file by double-clicking it or from Command Prompt

echo.
echo ======================================
echo AI Image Detector and Denormalization
echo Quick Start Setup (Windows)
echo ======================================
echo.

REM Check Python installation
echo [1/5] Checking Python installation...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo.
    echo ERROR: Python not found!
    echo Please install Python 3.8+ from https://www.python.org/
    echo Make sure to check "Add Python to PATH" during installation
    echo.
    pause
    exit /b 1
)

for /f "tokens=*" %%i in ('python --version') do set PYTHON_VERSION=%%i
echo OK - Python found: %PYTHON_VERSION%
echo.

REM Create virtual environment
echo [2/5] Creating virtual environment...
if exist "venv\" (
    echo INFO - Virtual environment already exists. Skipping...
) else (
    python -m venv venv
    echo OK - Virtual environment created
)
echo.

REM Activate virtual environment
echo [3/5] Activating virtual environment...
call venv\Scripts\activate.bat
echo OK - Virtual environment activated
echo.

REM Upgrade pip
echo [4/5] Upgrading pip...
python -m pip install --upgrade pip -q
echo OK - Pip upgraded
echo.

REM Install requirements
echo [5/5] Installing dependencies...
pip install -r requirements.txt -q
echo OK - Dependencies installed
echo.

echo ======================================
echo OK - Setup Complete!
echo ======================================
echo.
echo To run the application:
echo.
echo   streamlit run ai_detector_app.py
echo.
echo Then open your browser to:
echo   http://localhost:8501
echo.
echo.
pause
