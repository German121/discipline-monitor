@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist "app.py" goto failed
if not exist ".venv\Scripts\python.exe" (
    echo Creating a local Python 3.12 environment...
    py -3.12 -m venv ".venv" || goto failed
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip --disable-pip-version-check install -r requirements.txt || goto failed
set "MONITOR_START_CAMERA=1"
echo Open http://localhost:8501/ if the browser does not open automatically.
echo Press Ctrl+C to stop Streamlit.
"%PY%" -m streamlit run app.py --server.address 127.0.0.1 --server.headless false --server.port 8501 --browser.serverAddress localhost
if errorlevel 1 goto failed
exit /b 0

:failed
echo Check that the project has been extracted and Python 3.12 with py.exe is installed.
pause
exit /b 1
