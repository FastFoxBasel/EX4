@echo off
setlocal
set "SIM_DIR=%~dp0the simulation\the simulation build"
set "SIM_EXE=%SIM_DIR%\mini race car project sim.exe"

if not exist "%SIM_EXE%" (
    echo Could not find the Unity simulation executable:
    echo   "%SIM_EXE%"
    pause
    exit /b 1
)

start "" /D "%SIM_DIR%" "%SIM_EXE%"
