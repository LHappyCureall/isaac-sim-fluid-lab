@echo off
setlocal
call "%~dp0play_franka_air_hockey.bat" --vision %*
set "vision_exit=%errorlevel%"
if not "%vision_exit%"=="0" if "%~1"=="" pause
exit /b %vision_exit%
