@echo off
setlocal
call "%~dp0train_adaptive_regrasp.bat" --demo %*
exit /b %errorlevel%
