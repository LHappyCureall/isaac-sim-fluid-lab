@echo off
setlocal
set "sort_sdk=%~dp0..\.."
if defined ISAAC_SIM_ROOT set "sort_sdk=%ISAAC_SIM_ROOT%"
call "%sort_sdk%\python.bat" -B -u "%~dp0run_clutter_sorting.py" --mode train %*
exit /b %errorlevel%
