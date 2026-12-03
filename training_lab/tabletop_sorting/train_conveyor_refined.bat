@echo off
setlocal
set "sort_sdk=%~dp0..\.."
if defined ISAAC_SIM_ROOT set "sort_sdk=%ISAAC_SIM_ROOT%"
call "%sort_sdk%\python.bat" -X utf8 -B -u "%~dp0start_conveyor_refined.py" %*
exit /b %errorlevel%
