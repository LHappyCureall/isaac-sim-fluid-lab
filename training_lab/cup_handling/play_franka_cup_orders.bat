@echo off
setlocal
set "order_sdk=%~dp0..\..\python.bat"
if defined ISAAC_SIM_ROOT set "order_sdk=%ISAAC_SIM_ROOT%\python.bat"
if not exist "%order_sdk%" (
    echo Set ISAAC_SIM_ROOT to the Isaac Sim SDK containing python.bat.
    exit /b 2
)
call "%order_sdk%" -B -u "%~dp0..\..\projects\franka_cup_orders\run_order.py" %*
set "order_exit=%errorlevel%"
if not "%order_exit%"=="0" if "%~1"=="" pause
exit /b %order_exit%
