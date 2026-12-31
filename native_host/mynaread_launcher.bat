@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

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
    set "PYTHON_EXE=python"
  )
)

"%PYTHON_EXE%" -u "%~dp0mynaread_launcher.py"