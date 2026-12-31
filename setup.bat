@echo off
setlocal EnableExtensions
chcp 65001 >nul
title MynaRead - Setup

set "REPO_ROOT=%~dp0"
if "%REPO_ROOT:~-1%"=="\" set "REPO_ROOT=%REPO_ROOT:~0,-1%"
set "VENV_DIR=%REPO_ROOT%\.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

rem Handle --uninstall cleanly outside the venv so Windows does not lock .venv\Scripts\python.exe
set "IS_UNINSTALL=0"
for %%A in (%*) do (
  if /i "%%~A"=="--uninstall" set "IS_UNINSTALL=1"
)
if "%IS_UNINSTALL%"=="1" goto :do_uninstall

rem 1. Locate uv (install automatically if missing)
set "UV_EXE="
where uv >nul 2>nul
if not errorlevel 1 (
  for /f "delims=" %%I in ('where uv') do if not defined UV_EXE set "UV_EXE=%%I"
)
if not defined UV_EXE if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.local\bin\uv.exe"
if not defined UV_EXE if exist "%USERPROFILE%\.cargo\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.cargo\bin\uv.exe"

if not defined UV_EXE (
  echo [MynaRead] Installing uv - fast standalone Python manager...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "try { irm https://astral.sh/uv/install.ps1 | iex } catch { exit 1 }"
  if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.local\bin\uv.exe"
  if not defined UV_EXE if exist "%USERPROFILE%\.cargo\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.cargo\bin\uv.exe"
)

rem 2. Create project-local .venv (Python 3.11) if not already present
if not exist "%VENV_PY%" (
  if defined UV_EXE (
    echo [MynaRead] Creating isolated Python 3.11 environment in .venv ...
    "%UV_EXE%" venv "%VENV_DIR%" --python 3.11
  )
)

if not exist "%VENV_PY%" (
  echo [MynaRead] Falling back to system Python to create .venv ...
  where py >nul 2>nul
  if not errorlevel 1 (
    py -3.11 -m venv "%VENV_DIR%" 2>nul || py -3 -m venv "%VENV_DIR%"
  ) else (
    where python >nul 2>nul
    if errorlevel 1 (
      echo [ERROR] Neither uv nor Python was found.
      echo Install Python 3.11 from https://www.python.org/downloads/ and re-run setup.bat.
      goto :fail
    )
    python -m venv "%VENV_DIR%"
  )
)

if not exist "%VENV_PY%" (
  echo [ERROR] Failed to create virtual environment at %VENV_DIR%
  goto :fail
)

rem 3. Run cross-platform setup inside .venv
if defined UV_EXE set "MYNAREAD_UV=%UV_EXE%"
"%VENV_PY%" "%REPO_ROOT%\setup_mynaread.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
goto :done

:do_uninstall
echo [MynaRead] Uninstalling MynaRead...
if exist "%VENV_PY%" (
  "%VENV_PY%" "%REPO_ROOT%\native_host\mynaread_launcher.py" --uninstall
) else (
  where python >nul 2>nul
  if not errorlevel 1 python "%REPO_ROOT%\native_host\mynaread_launcher.py" --uninstall
)
if exist "%VENV_DIR%" (
  echo [MynaRead] Removing .venv ...
  rmdir /s /q "%VENV_DIR%"
)
echo [OK] Uninstalled. Saved transcripts, dictionaries, settings.json, and models were preserved.
set "EXIT_CODE=0"
goto :done

:fail
set "EXIT_CODE=1"

:done
echo.
rem Pause only when double-clicked from Explorer (cmd /c), not when run interactively in a terminal
setlocal EnableDelayedExpansion
set "_CMD=!cmdcmdline!"
echo(!_CMD!| find /i "/c" >nul
if not errorlevel 1 pause
endlocal
exit /b %EXIT_CODE%
