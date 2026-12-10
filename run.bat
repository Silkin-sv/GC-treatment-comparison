@echo off
setlocal

title GC Processing
cd /d "%~dp0"

echo ==========================================
echo   GC: chromatogram processing
echo ==========================================
echo.
echo Working directory: %CD%
echo.

if not exist "main.py" (
    echo ERROR: main.py was not found.
    echo Place run_processing.bat in the GC project folder.
    echo.
    pause
    exit /b 1)

where py >nul 2>nul
if %errorlevel%==0 (py main.py)
else (
    where python >nul 2>nul
    if %errorlevel%==0 (
        python main.py
    ) else (
        echo ERROR: Python was not found.
        echo Install Python or configure the project virtual environment.
        echo.
        pause
        exit /b 1
    )
)

set EXIT_CODE=%errorlevel%

echo.
if %EXIT_CODE%==0 (
    echo Processing completed successfully.
) else (
    echo Processing finished with an error. Exit code: %EXIT_CODE%
    echo Check the console output and the logs folder.
)

echo.
pause
exit /b %EXIT_CODE%