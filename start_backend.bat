@echo off
:: Start Ask Your Data FastAPI Backend on port 8080
:: Keeps your existing project on port 8000 untouched.

cd /d "%~dp0"
set API_BASE_URL=http://127.0.0.1:8080
set APP_PORT=8080

echo ========================================
echo  Starting Ask Your Data Backend
echo  Port: 8080
echo  URL:  http://127.0.0.1:8080
echo ========================================
echo.

python -m app.api.main

pause
