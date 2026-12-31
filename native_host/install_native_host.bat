@echo off
setlocal
chcp 65001 >nul
title MynaRead - Register Native Host

set "PYTHON_EXE="
if defined MYNAREAD_PYTHON (
  if exist "%MYNAREAD_PYTHON%" set "PYTHON_EXE=%MYNAREAD_PYTHON%"
)
if not defined PYTHON_EXE (
  if exist "%~dp0..\.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0..\.venv\Scripts\python.exe"
  ) else if exist "%USERPROFILE%\miniconda3\envs\mynaread\python.exe" (
    set "PYTHON_EXE=%USERPROFILE%\miniconda3\envs\mynaread\python.exe"
  ) else if exist "%USERPROFILE%\anaconda3\envs\mynaread\python.exe" (
    set "PYTHON_EXE=%USERPROFILE%\anaconda3\envs\mynaread\python.exe"
  ) else if exist "%USERPROFILE%\.conda\envs\mynaread\python.exe" (
    set "PYTHON_EXE=%USERPROFILE%\.conda\envs\mynaread\python.exe"
  ) else (
    where python >nul 2>nul
    if not errorlevel 1 (
      set "PYTHON_EXE=python"
    ) else (
      echo [ERROR] Python executable not found.
      echo Run setup.bat first, or set MYNAREAD_PYTHON.
      pause
      exit /b 1
    )
  )
)

"%PYTHON_EXE%" "%~dp0mynaread_launcher.py" --install %*
echo.
pause
