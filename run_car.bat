@echo off
setlocal
cd /d "%~dp0"

if exist "my-car-control-master\.venv\Scripts\python.exe" (
    "my-car-control-master\.venv\Scripts\python.exe" "main.py" %*
) else if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "main.py" %*
) else (
    python "main.py" %*
)

if errorlevel 1 (
    echo.
    echo If Python packages are missing, install them once with:
    echo   pip install -r requirements.txt
    pause
)
