@echo off
cd backend || exit /b 1

echo Starting EnergyIQ API...
start /b "" uvicorn energyiq.api.main:app

:wait_for_api
curl -s http://127.0.0.1:8000 >nul 2>&1
if %errorlevel% neq 0 (
    timeout /t 1 /nobreak >nul
    goto wait_for_api
)

echo API is ready! Launching dashboard...
start /b "" streamlit run ../frontend/dashboard.py

echo(
echo Both servers are running. Press any key to stop them...
pause >nul

echo Stopping servers...
taskkill /F /IM uvicorn.exe >nul 2>&1
taskkill /F /IM streamlit.exe >nul 2>&1
echo Done!
