@echo off
setlocal
set "cup_sdk=%~dp0..\.."
if defined ISAAC_SIM_ROOT set "cup_sdk=%ISAAC_SIM_ROOT%"
if not exist "%cup_sdk%\python.bat" (
    echo Set ISAAC_SIM_ROOT to the Isaac Sim SDK containing python.bat.
    exit /b 2
)
call "%cup_sdk%\python.bat" -B -u "%~dp0vision_training\train.py" --stage demo --out "%cup_sdk%\training_lab\runs\cup_handling\demo_%RANDOM%_%RANDOM%" %*
exit /b %errorlevel%
