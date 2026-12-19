@echo off
cd /d "%~dp0"
where ffmpeg >nul 2>nul || echo [!] ffmpeg is not on PATH. The FFT check needs it: https://ffmpeg.org/download.html
py -m pip install -r requirements.txt
start "" http://127.0.0.1:5000
py app.py
pause
