@echo off
setlocal
cd /d "%~dp0"
set "PY=..\..\venv\Scripts\python.exe"
if not exist "%PY%" set "PY=..\..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=..\..\python_embeded\python.exe"
if not exist "%PY%" (
  echo Forge Python not found. Run manage.py disable with your Forge Python.
  pause
  exit /b 1
)
"%PY%" manage.py disable
if errorlevel 1 echo Operation failed. See error above.
pause
