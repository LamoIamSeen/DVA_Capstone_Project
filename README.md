# DVA: Digital Video Authentication web app

Upload one video and three checks run on it, followed by one combined verdict:

| # | Check | Source code | What it tells you |
|---|-------|-------------|-------------------|
| 1 | **C2PA provenance** | `modules/c2pa_check.py` (your `C2PA.py`) | A signed manifest saying the file is AI-generated, signed and unchanged, or tampered |
| 2 | **FFT noise spectrum** | `modules/fft_detect.py` (your `fft_detect_tool.py`) | Weak AI/real hint from the slope of the fine-noise spectrum (~65%) |
| 3 | **PRNU sensor fingerprint** | `src/*`, `prnu/*` (your PRNU project) | Whether the sensor noise matches one of your reference cameras |

Your three modules are included **unchanged**. The new code is the `dva/` folder (adapters + fusion),
`app.py` (Flask server) and `templates/` + `static/` (the GUI).

## Run it

1. Install **Python 3.10 - 3.13** and **ffmpeg** (on PATH or set in `config.py`; the FFT check uses it).
2. Windows: double-click `run_windows.bat`. Mac/Linux: `sh run.sh`.
   Or manually: `pip install -r requirements.txt` then `python app.py`.
3. Open http://127.0.0.1:5000

## First-time setup: camera fingerprints

PRNU can only confirm cameras it has a fingerprint for.

1. Put reference videos in `data/reference_videos/<CameraName>/` (same layout as `main.py`).
2. Build fingerprints with your PRNU project's `main.py` (or `prnu_adapter.build_fingerprints`), which saves
   them to `data/fingerprints/` with a checksum.

If you already have `.npy` + `.json` fingerprints from `main.py`, copy them into `data/fingerprints/`
and they will be used directly.

## Using your existing PRNU data

Copy your PRNU project's `data\fingerprints` and `data\reference_videos` folders into `DVA_WebApp\data\`
(or point `config.py` at them). `data\frames` and `data\test_videos` are **not** needed: the app makes
its own temporary frames and you upload test videos in the browser.

- Fingerprints with "AI" as a word in their name (`AI-Videos_v`, `AI_Videos_h`) are treated as
  **AI reference sets**: a match gives "Likely AI-generated", never "Authentic". Change with
  `AI_REFERENCE_CAMERAS` in `config.py`.
- Only one fingerprint per camera: `Iphone14_Pro_Max` duplicates `Iphone_14_Pro_Max`, so it is listed in
  `IGNORE_FINGERPRINTS`. Two fingerprints of the same camera would make every video from it "Ambiguous".
  The console warns about duplicates at startup.

## How the final verdict is decided (`dva/fusion.py`)

The checks are not equally strong, so instead of averaging them the app applies these rules in order:

1. C2PA declares AI → **AI-generated**
2. PRNU matches a reference camera → **Authentic camera footage**
3. C2PA signature broken → **Modified after signing**
4. PRNU matches an AI reference set → **Likely AI-generated**
5. Trusted C2PA signature, no AI declared → **Signed provenance, no AI declared**
6. Otherwise only FFT is left → **Inconclusive: weak AI / weak real indication**

A PRNU "no match" is **not** treated as evidence of AI. It only means the video is not from a camera in
your library. Conflicts (e.g. PRNU match + FFT says AI) are shown as notes under the verdict.

## Settings: edit `config.py`

All paths are in **`config.py`**. Use full paths with an `r` in front:

```python
FFMPEG_PATH          = r"C:\ffmpeg\bin\ffmpeg.exe"          # or the bin folder
FINGERPRINTS_DIR     = r"C:\Users\me\Desktop\PRNU\data\fingerprints"
REFERENCE_VIDEOS_DIR = r"C:\Users\me\Desktop\PRNU\data\reference_videos"
```

Restart the app after editing. The console prints the paths it is using and how many fingerprints
it found. Also in `config.py`: `PCE_THRESHOLD` (45, as in
`main.py`), `KEEP_UPLOADS`, `MAX_UPLOAD_MB`.

`PRESETS` in `app.py` sets the PRNU frames: *Quick* = 60, *Standard* = 200 (as in `main.py`).

- `DVA_HOST` / `DVA_PORT` environment variables: to reach the app from other machines on your network,
  set `DVA_HOST=0.0.0.0`.

Jobs run one at a time because PRNU is CPU-heavy; extra uploads wait in a queue.

## Deploying on a server

**1. System requirements**

| What | Version | Install |
|------|---------|---------|
| Python | 3.10 - 3.13 | python.org / your package manager |
| ffmpeg | any recent (tested 6.1) | Ubuntu/Debian: `sudo apt install ffmpeg` · Windows: `winget install ffmpeg` · macOS: `brew install ffmpeg` |

**2. Python packages:** `pip install -r requirements.txt` (full list with tested versions inside).

**3. Run with a production server** instead of `python app.py`:

- Windows / any OS:
  `waitress-serve --listen=0.0.0.0:8000 --threads=8 app:app`
- Linux / macOS:
  `gunicorn -w 1 --threads 8 --timeout 600 -b 0.0.0.0:8000 app:app`

Keep **one worker process** (`-w 1`): the job queue and progress live in memory. Use threads for concurrency.
`--timeout 600` stops gunicorn from killing the upload of a large video.

**4. Docker (optional):** a `Dockerfile` is included (Python 3.13 + ffmpeg + gunicorn):
```
docker build -t dva .
docker run -p 8000:8000 -v "$PWD/data:/app/data" -v "$PWD/results:/app/results" dva
```

**Behind nginx**, allow large uploads: `client_max_body_size 500M;` and `proxy_read_timeout 600s;`.

## Output

Each analysis writes to `results/web/<job-id>/`:
- `report.json`: all three module results + final verdict
- `prnu/`: the Evaluator's per-camera PCE charts and the ranking report (`*_ranking.txt/png`)

Past runs are listed in the **History** tab.

## Pages

- **Home**: plain-language explanation of the three checks and how the verdict is chosen
- **Analyze**: upload a video and see the results (C2PA → PRNU → FFT, PRNU ranking shows the top 5 cameras)
- **History**: past analyses
- **About us**: the project, the analysis pipeline and the team

## Folder layout

```
app.py                  Flask server + job queue
dva/                    adapters (shared analyze() contract) + fusion.py
modules/                C2PA and FFT tools (unchanged)
src/, prnu/             PRNU project (unchanged); main.py still works on its own
templates/, static/     web GUI
data/reference_videos/  one sub-folder per camera
data/fingerprints/      built fingerprints (.npy + .json)
```

## Note on the old compiled adapters

The `dva_*_adapter.pyc` files were not reused. The old C2PA adapter reported "Apple iPhone 14 Pro /
Valid Signature" whenever the file name contained "iphone" or "apple", without checking anything,
and the old FFT adapter used a different method from `fft_detect_tool.py`.
The new adapters in `dva/` keep the same `analyze(video_path, options)` contract and call your real code.

## File check and upload security

Every upload goes through `dva/intake.py` before any engine runs:

| Result | Example | What happens |
|---|---|---|
| Empty file | 0 bytes, or a file of only zeros | Refused, no engine run |
| Too small | under 1 KB | Refused |
| Not a video | an .exe, .zip, PDF or script renamed to .mp4 | Refused and deleted at once |
| Header destroyed, data inside | first bytes overwritten | Refused, reports how much data is still there |
| Index missing | recording cut off before the 'moov' index | Refused |
| No video track / undecodable | audio-only, broken frames | Refused |
| Truncated but readable | download cut off | Analyzed, with a warning on the verdict |

Other protections: extension allow-list, `MAX_UPLOAD_MB`, random upload folders and
sanitized file names, a per-IP upload limit (`UPLOADS_PER_10_MIN`) and a queue cap (`MAX_QUEUE`)
in config.py, a 20 s timeout on the decode test, SHA-256 of every upload in the report,
server paths removed from error messages, and security headers (CSP, nosniff, frame-deny).
Not covered yet: user accounts/login and HTTPS (put it behind a reverse proxy for HTTPS).
