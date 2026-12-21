@echo off
setlocal
where python >nul 2>&1
if errorlevel 1 (
    echo Install Python 3.11 or newer with Tk. See QUICKSTART.md.
    pause
    exit /b 1
)
python -B "%~dp0launch.py" %*
set "result=%errorlevel%"
if not "%result%"=="0" if "%~1"=="" pause
exit /b %result%
