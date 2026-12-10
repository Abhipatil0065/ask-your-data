@echo off
:: Start Ask Your Data - Backend + Frontend together
:: Backend on port 8002, Frontend on port 8501
:: Your existing project on port 8000 is NOT affected.

cd /d "%~dp0"

echo ========================================
echo  Ask Your Data - Starting Both Services
echo ========================================
echo.

echo [1/2] Starting Backend on port 8080...
start "AskYourData-Backend" cmd /k "set API_BASE_URL=http://127.0.0.1:8080 & set APP_PORT=8080 & python -m app.api.main"

timeout /t 3 >nul

echo [2/2] Starting Frontend on port 8501...
start "AskYourData-Frontend" cmd /k "set API_BASE_URL=http://127.0.0.1:8080 & streamlit run frontend/streamlit_app.py"

echo.
echo ========================================
echo  Both services are starting.
echo  Backend:  http://127.0.0.1:8080
echo  Frontend: http://localhost:8501
echo ========================================
echo  Open http://localhost:8501 in your browser.
echo ========================================

pause
