@echo off
setlocal
set "cell_sdk=%~dp0..\..\python.bat"
if defined ISAAC_SIM_ROOT set "cell_sdk=%ISAAC_SIM_ROOT%\python.bat"
if not exist "%cell_sdk%" (
    echo Set ISAAC_SIM_ROOT to the Isaac Sim SDK containing python.bat.
    exit /b 2
)
call "%cell_sdk%" -B -u "%~dp0..\..\projects\franka_cup_cell\run_cell.py" --policy "%~dp0..\..\projects\franka_cup_cell\policy.json" --seed 13011 %*
set "cell_exit=%errorlevel%"
if not "%cell_exit%"=="0" if "%~1"=="" pause
exit /b %cell_exit%
