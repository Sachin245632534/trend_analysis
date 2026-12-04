@echo off
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
  py server.py
) else if exist "X:\python\python.exe" (
  "X:\python\python.exe" server.py
) else (
  python server.py
)
if errorlevel 1 pause
