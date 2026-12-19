#!/usr/bin/env sh
cd "$(dirname "$0")"
command -v ffmpeg >/dev/null || echo "[!] ffmpeg is not on PATH. The FFT check needs it."
python3 -m pip install -r requirements.txt
python3 app.py
