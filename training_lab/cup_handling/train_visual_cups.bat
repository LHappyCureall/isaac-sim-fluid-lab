@echo off
setlocal
if /I "%~1"=="--help" (
    echo Run localization, conditional regrasp, then conveyor picking.
    echo Usage: train_visual_cups.bat [new-output-directory]
    exit /b 0
)
set "cup_sdk=%~dp0..\.."
if defined ISAAC_SIM_ROOT set "cup_sdk=%ISAAC_SIM_ROOT%"
if not exist "%cup_sdk%\python.bat" (
    echo Set ISAAC_SIM_ROOT to the Isaac Sim SDK containing python.bat.
    exit /b 2
)
set "study=%~f1"
if not defined study set "study=%cup_sdk%\training_lab\runs\cup_handling\study_%RANDOM%_%RANDOM%"
if exist "%study%" (
    echo Choose a new output directory.
    exit /b 2
)
echo Study directory: "%study%"
for %%S in (localization recovery conveyor) do (
    call "%cup_sdk%\python.bat" -B -u "%~dp0vision_training\train.py" --stage %%S --out "%study%" --headless
    if errorlevel 1 exit /b 1
    if not exist "%study%\%%S\complete.json" exit /b 1
)
exit /b 0
