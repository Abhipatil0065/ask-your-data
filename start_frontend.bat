@echo off
:: Start Ask Your Data Streamlit Frontend on port 8501
:: Connects to backend at http://127.0.0.1:8002

cd /d "%~dp0"
set API_BASE_URL=http://127.0.0.1:8080

echo ========================================
echo  Starting Ask Your Data Frontend
echo  Port: 8501
echo  URL:  http://localhost:8501
echo  Backend: http://127.0.0.1:8002
echo ========================================
echo.

streamlit run frontend/streamlit_app.py

pause
