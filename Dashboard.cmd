@echo off
cd /d "%~dp0backend" || exit /b 1

if not exist .venv\Scripts\activate.bat (
    echo No virtual environment found. Run Setup.cmd first.
    pause
    exit /b 1
)
call .venv\Scripts\activate.bat

echo Starting EnergyIQ API...
start /b "" uvicorn energyiq.api.main:app

set tries=0
:wait_for_api
curl -s -o nul http://127.0.0.1:8000/health && goto api_ready
set /a tries+=1
if %tries% geq 60 (
    echo The API did not start. See the error above.
    goto stop
)
ping -n 2 127.0.0.1 >nul
goto wait_for_api

:api_ready
echo API is ready! Launching dashboard...
start /b "" streamlit run ../frontend/dashboard.py --server.headless true

:wait_for_dashboard
curl -s -o nul http://localhost:8501 || (
    ping -n 2 127.0.0.1 >nul
    goto wait_for_dashboard
)
start "" http://localhost:8501

echo(
echo Both servers are running at http://localhost:8501. Press any key to stop them...
pause >nul

:stop
echo Stopping servers...
taskkill /F /T /IM uvicorn.exe >nul 2>&1
taskkill /F /T /IM streamlit.exe >nul 2>&1
echo Done!
