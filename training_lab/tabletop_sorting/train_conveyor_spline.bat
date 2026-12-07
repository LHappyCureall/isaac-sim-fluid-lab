@echo off
setlocal
set "ISAAC_PATH=%ISAAC_SIM_ROOT%"
if not defined ISAAC_PATH if exist "%~dp0..\..\python.bat" set "ISAAC_PATH=%~dp0..\.."
if not defined ISAAC_PATH (
    echo Set ISAAC_SIM_ROOT to your Isaac Sim installation before running this script.
    exit /b 1
)
"%ISAAC_PATH%\python.bat" -X utf8 -B -u "%~dp0train_conveyor_spline.py" %*
