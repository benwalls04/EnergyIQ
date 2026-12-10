@echo off
cd backend || exit /b 1

pip install -r ../frontend/requirements.txt || exit /b 1
python -m scripts.build_db --replay || exit /b 1
python -m scripts.generate_emails --resume ../data/logs/emails.json || exit /b 1

cd ..
echo(
echo Setup complete!
pause
