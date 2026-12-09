@echo off
setlocal
cd /d "%~dp0"

set "PYTHON=%~dp0.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo BoBot virtual environment Python was not found:
    echo %PYTHON%
    pause
    exit /b 1
)

"%PYTHON%" -m gui.qt_app
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo BoBot GUI exited with code %EXIT_CODE%.
    pause
)

exit /b %EXIT_CODE%
