@echo off
cd /d "%~dp0backend" || goto :fail

if not exist .venv\Scripts\python.exe (
    echo Creating the virtual environment...
    python -m venv .venv || goto :fail
)
call .venv\Scripts\activate.bat || goto :fail

python -m pip install -r requirements.txt || goto :fail
python -m pip install -r ..\frontend\requirements.txt || goto :fail
python -m scripts.build_db || goto :fail
python -m scripts.generate_emails --resume ..\data\logs\emails.json || goto :fail

echo(
echo Setup complete!
pause
exit /b 0

:fail
echo(
echo Setup failed. See the error above.
pause
exit /b 1
