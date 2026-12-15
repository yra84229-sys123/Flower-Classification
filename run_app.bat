@echo off
setlocal
cd /d "%~dp0"

echo Starting Flower Classification App...

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Project virtual environment was not found.
    echo Expected: %CD%\.venv\Scripts\python.exe
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m streamlit run app.py

echo.
echo Application stopped.
pause
