@echo off
title Void Strike
cd /d "%~dp0"
echo ============================================
echo   VOID STRIKE - installing libraries...
echo ============================================
where python >nul 2>nul
if %errorlevel%==0 (set PY=python) else (set PY=py)
%PY% --version >nul 2>nul
if errorlevel 1 (
  echo.
  echo Python is not installed.
  echo Install it from https://www.python.org/downloads/
  echo and TICK "Add python.exe to PATH" during setup.
  echo.
  pause
  exit /b
)
%PY% -m pip install -r requirements.txt --disable-pip-version-check -q
echo Starting the game...
%PY% main.py
echo.
echo The game has closed. If you see an error above, take a photo of it.
pause
