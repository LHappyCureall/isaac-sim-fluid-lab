@echo off
setlocal
set "sdk_launcher=%~dp0..\..\python.bat"
if defined ISAAC_SIM_ROOT set "sdk_launcher=%ISAAC_SIM_ROOT%\python.bat"
if not exist "%sdk_launcher%" (
    echo Set ISAAC_SIM_ROOT to the Isaac Sim SDK containing python.bat.
    exit /b 2
)
call "%sdk_launcher%" -B -u "%~dp0..\..\projects\franka_air_hockey\play_hockey.py" %*
set "match_exit=%errorlevel%"
if not "%match_exit%"=="0" if "%~1"=="" pause
exit /b %match_exit%
