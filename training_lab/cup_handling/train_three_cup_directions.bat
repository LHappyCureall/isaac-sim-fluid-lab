@echo off
setlocal
set "cup_sdk=%~dp0..\.."
if defined ISAAC_SIM_ROOT set "cup_sdk=%ISAAC_SIM_ROOT%"
call "%cup_sdk%\python.bat" -B -u "%~dp0vision_training\train_cup_directions.py" %*
exit /b %errorlevel%
