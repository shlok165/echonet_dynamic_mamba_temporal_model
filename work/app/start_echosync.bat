@echo off
rem EchoSync demo: starts the local model server and opens the interface in the browser.
cd /d "%~dp0"
start "" /b cmd /c "timeout /t 6 >nul & start http://127.0.0.1:8765/"
"E:\echo_project\venv\Scripts\python.exe" -W ignore server.py
