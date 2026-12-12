@echo off
setlocal
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0internal\bootstrap.ps1" %*
exit /b %ERRORLEVEL%
