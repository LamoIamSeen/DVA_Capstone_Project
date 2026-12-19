# -*- coding: UTF-8 -*-
"""
app.py — DVA web app: C2PA + FFT + PRNU on one uploaded video.

    pip install -r requirements.txt
    python app.py            # then open http://127.0.0.1:5000

Jobs run one at a time in a background worker (PRNU is CPU-heavy), and the page
polls /api/jobs/<id> for live progress.
"""
import json
import re
import logging
import os
import queue
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
from flask import Flask, Response, abort, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)  # the PRNU modules use relative data/ paths, as in main.py

import config  # noqa: E402  (all paths live in config.py)
from dva import c2pa_adapter, fft_adapter, prnu_adapter, fusion, intake  # noqa: E402


def _path(value: str, default: str) -> Path:
    """Resolve a config path: absolute as-is, relative to this folder otherwise."""
    v = (value or default).strip().strip('"')
    if os.name != "nt":
        v = v.replace("\\", "/")
    p = Path(os.path.expandvars(os.path.expanduser(v)))
    return p if p.is_absolute() else (ROOT / p)


# ─── Settings (edit config.py, not here) ─────────────────────────────────────
REFERENCE_DIR = _path(config.REFERENCE_VIDEOS_DIR, r"data\reference_videos")
FINGERPRINT_DIR = _path(config.FINGERPRINTS_DIR, r"data\fingerprints")
UPLOAD_DIR = _path(config.UPLOAD_DIR, "uploads")
WORK_DIR = _path(config.WORK_DIR, "work")
RESULTS_DIR = _path(config.RESULTS_DIR, r"results\web")
KEEP_UPLOADS = bool(config.KEEP_UPLOADS)
MAX_UPLOAD_MB = int(config.MAX_UPLOAD_MB)
PCE_THRESHOLD = float(config.PCE_THRESHOLD)
AI_REFS = getattr(config, "AI_REFERENCE_CAMERAS", "auto")
IGNORE_FPS = list(getattr(config, "IGNORE_FINGERPRINTS", []) or [])
if config.FFMPEG_PATH:
    os.environ["FFMPEG_PATH"] = str(_path(config.FFMPEG_PATH, ""))
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
MAX_QUEUE = int(getattr(config, "MAX_QUEUE", 10))                 # jobs waiting at once
RATE_LIMIT = int(getattr(config, "UPLOADS_PER_10_MIN", 20))       # uploads per client IP
JOB_ID_RE = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")
PRESETS = {                      # frames sampled from the test video for PRNU
    "quick": {"max_frames": 60, "skip_frames": 15},
    "standard": {"max_frames": 200, "skip_frames": 15},   # main.py settings
}

for d in (REFERENCE_DIR, FINGERPRINT_DIR, UPLOAD_DIR, WORK_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
                    datefmt="%H:%M:%S")
for h in logging.getLogger().handlers:   # keep per-frame DEBUG lines out of the console
    h.setLevel(logging.INFO)
log = logging.getLogger("DVA.App")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


# ─── JSON helper (numpy-safe) ────────────────────────────────────────────────
def _np_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def jresp(obj, status=200):
    return Response(json.dumps(obj, default=_np_default), status=status, mimetype="application/json")


# ─── Job store + single worker ───────────────────────────────────────────────
JOBS: dict = {}
JOB_LOCK = threading.Lock()
WORK_Q: "queue.Queue[str]" = queue.Queue()
MODULES = ("c2pa", "prnu", "fft")   # run + display order


def _new_job(kind, **extra):
    jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    job = {"id": jid, "kind": kind, "state": "queued", "created": time.time(),
           "log": [], "error": None, **extra}
    if kind == "analyze":
        job["modules"] = {m: {"state": "waiting", "progress": 0.0, "message": "", "result": None} for m in MODULES}
        job["final"] = None
    with JOB_LOCK:
        JOBS[jid] = job
    WORK_Q.put(jid)
    return job


def _log(job, msg):
    line = f"{time.strftime('%H:%M:%S')}  {msg}"
    with JOB_LOCK:
        job["log"].append(line)
        del job["log"][:-300]


def _set_mod(job, mod, **kw):
    with JOB_LOCK:
        job["modules"][mod].update(kw)


def _run_analysis(job):
    video = job["video_path"]
    results_dir = RESULTS_DIR / job["id"]
    frames_dir = WORK_DIR / job["id"] / "frames"
    results_dir.mkdir(parents=True, exist_ok=True)

    runners = {
        "c2pa": lambda cb: c2pa_adapter.analyze(video),
        "fft": lambda cb: fft_adapter.analyze(video),
        "prnu": lambda cb: prnu_adapter.analyze(video, {
            **PRESETS[job["preset"]],
            "fingerprints_dir": str(FINGERPRINT_DIR),
            "pce_threshold": PCE_THRESHOLD,
            "ai_reference_cameras": AI_REFS,
            "ignore_fingerprints": IGNORE_FPS,
            "frames_dir": str(frames_dir),
            "results_dir": str(results_dir),
            "claimed_camera": job.get("claimed_camera") or None,
            "display_name": job["filename"],
            "progress": cb,
        }),
    }
    results = {}
    for mod in MODULES:
        _set_mod(job, mod, state="running", message="Starting…")
        _log(job, f"[{mod.upper()}] started")

        def cb(msg, frac=None, _m=mod):
            kw = {"message": msg}
            if frac is not None:
                kw["progress"] = max(0.0, min(1.0, float(frac)))
            _set_mod(job, _m, **kw)
            if not msg.startswith("Frame "):
                _log(job, f"[{_m.upper()}] {msg}")

        try:
            res = runners[mod](cb)
        except Exception as e:  # adapters already catch, this is a last resort
            res = {"module": mod, "status": "error", "confidence": 0.0, "verdict": "Crashed",
                   "details": {}, "error": f"{e}\n{traceback.format_exc(limit=3)}"}
        res["error"] = intake.clean_error(res.get("error"), video, WORK_DIR, ROOT)
        results[mod] = res
        _set_mod(job, mod, state="done", progress=1.0, message=res["verdict"], result=res)
        _log(job, f"[{mod.upper()}] {res['status']}: {res['verdict']} ({res.get('elapsed_s', 0)} s)")

    final = fusion.combine(results["c2pa"], results["fft"], results["prnu"])
    chk = job.get("intake") or {}
    if chk.get("status") == "warning":
        final["notes"] = [f"File check: {chk['title']}. {chk['reason']}"] + list(final.get("notes") or [])
    with JOB_LOCK:
        job["final"] = final
    _log(job, f"FINAL: {final['title']}")

    report = {k: job[k] for k in ("id", "filename", "created", "preset", "claimed_camera")}
    report.update({"intake": job.get("intake"), "final": final, "results": results})
    (results_dir / "report.json").write_text(json.dumps(report, indent=2, default=_np_default), encoding="utf-8")

    shutil.rmtree(WORK_DIR / job["id"], ignore_errors=True)
    if not KEEP_UPLOADS:
        shutil.rmtree(Path(video).parent, ignore_errors=True)


def _run_build(job):
    def cb(msg, frac=None):
        if frac is not None:
            with JOB_LOCK:
                job["progress"] = frac
        _log(job, msg)

    rep = prnu_adapter.build_fingerprints(str(REFERENCE_DIR), str(FINGERPRINT_DIR),
                                          str(WORK_DIR / job["id"] / "frames"),
                                          rebuild=job.get("rebuild", False), progress=cb)
    shutil.rmtree(WORK_DIR / job["id"], ignore_errors=True)
    with JOB_LOCK:
        job["report"] = rep


def _worker():
    while True:
        jid = WORK_Q.get()
        job = JOBS.get(jid)
        if not job:
            continue
        with JOB_LOCK:
            job["state"] = "running"
            job["started"] = time.time()
        try:
            (_run_analysis if job["kind"] == "analyze" else _run_build)(job)
            state = "done"
        except Exception as e:
            log.exception("Job %s failed", jid)
            job["error"] = str(e)
            state = "error"
        with JOB_LOCK:
            job["state"] = state
            job["finished"] = time.time()


_WORKER_LOCK = threading.Lock()
_WORKER_STARTED = False


def start_worker():
    """Start the single background job thread once per process (dev server, waitress or gunicorn)."""
    global _WORKER_STARTED
    with _WORKER_LOCK:
        if not _WORKER_STARTED:
            threading.Thread(target=_worker, daemon=True, name="dva-worker").start()
            _WORKER_STARTED = True


# ─── Security ────────────────────────────────────────────────────────────────
_RATE = {}
_RATE_LOCK = threading.Lock()


def _rate_ok(ip):
    """Simple sliding window: at most RATE_LIMIT uploads per IP per 10 minutes."""
    now = time.time()
    with _RATE_LOCK:
        hits = [t for t in _RATE.get(ip, []) if now - t < 600]
        if len(hits) >= RATE_LIMIT:
            _RATE[ip] = hits
            return False
        hits.append(now)
        _RATE[ip] = hits
        return True


@app.after_request
def _security_headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    resp.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
    resp.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    resp.headers.setdefault("Content-Security-Policy",
                            "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; "
                            "style-src 'self' 'unsafe-inline'; script-src 'self'; object-src 'none'; "
                            "base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
    resp.headers.pop("Server", None)
    return resp


@app.errorhandler(500)
def _server_error(_e):
    return jresp({"error": "Internal error. Details are in the server console."}, 500)


# ─── Routes ──────────────────────────────────────────────────────────────────
@app.before_request
def _ensure_worker():
    start_worker()


@app.get("/")
def index():
    return render_template("index.html", max_mb=MAX_UPLOAD_MB)


@app.get("/api/cameras")
def api_cameras():
    return jresp({"cameras": prnu_adapter.list_cameras(str(REFERENCE_DIR), str(FINGERPRINT_DIR), AI_REFS, IGNORE_FPS),
                  "reference_dir": str(REFERENCE_DIR), "fingerprints_dir": str(FINGERPRINT_DIR),
                  "ffmpeg": fft_adapter.ensure_ffmpeg()})


@app.post("/api/cameras/<name>/videos")
def api_add_reference(name):
    safe = secure_filename(name).strip("._")
    if not safe:
        return jresp({"error": "Invalid camera name"}, 400)
    files = request.files.getlist("videos")
    if not files:
        return jresp({"error": "No files"}, 400)
    dest = REFERENCE_DIR / safe
    dest.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        if ext not in VIDEO_EXTS:
            continue
        fname = secure_filename(f.filename) or f"ref_{uuid.uuid4().hex[:6]}{ext}"
        f.save(dest / fname)
        saved.append(fname)
    return jresp({"camera": safe, "saved": saved})


@app.post("/api/fingerprints/build")
def api_build():
    body = request.get_json(silent=True) or {}
    job = _new_job("build", rebuild=bool(body.get("rebuild")), progress=0.0)
    return jresp({"job_id": job["id"]})


@app.post("/api/analyze")
def api_analyze():
    if not _rate_ok(request.remote_addr or "?"):
        return jresp({"error": "Too many uploads from this address. Wait a few minutes and try again."}, 429)
    if WORK_Q.qsize() >= MAX_QUEUE:
        return jresp({"error": "The server is busy (queue full). Try again shortly."}, 503)
    f = request.files.get("video")
    if not f or not f.filename:
        return jresp({"error": "No video uploaded"}, 400)
    ext = Path(f.filename).suffix.lower()
    if ext not in VIDEO_EXTS:
        return jresp({"error": f"Unsupported type '{ext}'. Use {', '.join(sorted(VIDEO_EXTS))}"}, 400)
    preset = request.form.get("preset", "standard")
    if preset not in PRESETS:
        preset = "standard"

    tmp_id = uuid.uuid4().hex[:12]
    folder = UPLOAD_DIR / tmp_id
    folder.mkdir(parents=True)
    stem = secure_filename(Path(f.filename).stem) or "video"
    path = folder / f"{stem}{ext}"
    f.save(path)
    claimed = request.form.get("claimed_camera") or None
    if claimed and not re.fullmatch(r"[\w .()-]{1,80}", claimed):
        claimed = None

    # File check first: empty, disguised, corrupted -> refused before any engine runs
    try:
        chk = intake.check(path, Path(f.filename).name)
    except Exception as e:                                    # the check itself must never crash the app
        log.exception("File check failed")
        chk = {"status": "rejected", "code": "CHECK_FAILED", "title": "File could not be checked",
               "reason": intake.clean_error(str(e), path), "checks": [], "facts": {}}
    log.info("File check %s: %s (%s)", Path(f.filename).name, chk["code"], chk["status"])
    if chk["status"] == "rejected":
        shutil.rmtree(folder, ignore_errors=True)             # never keep a refused file, even with KEEP_UPLOADS
        job = _rejected_job(Path(f.filename).name, preset, claimed, chk)
        return jresp({"job_id": job["id"]})

    job = _new_job("analyze", filename=Path(f.filename).name, video_path=str(path), preset=preset,
                   claimed_camera=claimed, intake=chk,
                   size_mb=round(path.stat().st_size / 1e6, 1))
    return jresp({"job_id": job["id"]})


def _rejected_job(filename, preset, claimed, chk):
    """A finished job for a file that failed the check: no engine is run, but it is reported and kept in history."""
    jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    skipped = {"status": "skipped", "confidence": 0.0, "verdict": "Not run: file failed the check",
               "details": {}, "error": None, "elapsed_s": 0}
    final = {"code": "REJECTED", "title": chk["title"], "tone": "rejected", "basis": chk["reason"],
             "notes": ["No engine was run on this file.", "Upload the original or a repaired copy to analyze it."],
             "evidence": []}
    job = {"id": jid, "kind": "analyze", "state": "done", "created": time.time(), "finished": time.time(),
           "log": [], "error": None, "filename": filename, "preset": preset, "claimed_camera": claimed,
           "intake": chk, "final": final,
           "modules": {m: {"state": "skipped", "progress": 0, "message": skipped["verdict"],
                           "result": {**skipped, "module": m}} for m in MODULES}}
    with JOB_LOCK:
        JOBS[jid] = job
    d = RESULTS_DIR / jid
    d.mkdir(parents=True, exist_ok=True)
    report = {k: job[k] for k in ("id", "filename", "created", "preset", "claimed_camera", "intake", "final")}
    report["results"] = {m: job["modules"][m]["result"] for m in MODULES}
    (d / "report.json").write_text(json.dumps(report, indent=2, default=_np_default), encoding="utf-8")
    return job


@app.get("/api/jobs/<jid>")
def api_job(jid):
    if not JOB_ID_RE.match(jid):
        abort(404)
    job = JOBS.get(jid)
    if job:
        with JOB_LOCK:
            snap = json.loads(json.dumps({k: v for k, v in job.items() if k != "video_path"}, default=_np_default))
        snap["queue_position"] = list(WORK_Q.queue).index(jid) + 1 if jid in WORK_Q.queue else 0
        return jresp(snap)
    rep = RESULTS_DIR / secure_filename(jid) / "report.json"   # finished job from an earlier session
    if rep.exists():
        data = json.loads(rep.read_text(encoding="utf-8"))
        data.update(kind="analyze", state="done", log=[],
                    modules={m: {"state": "skipped" if r.get("status") == "skipped" else "done", "progress": 1, "message": r["verdict"], "result": r}
                             for m, r in data["results"].items()})
        return jresp(data)
    abort(404)


@app.get("/api/history")
def api_history():
    out = []
    for rep in sorted(RESULTS_DIR.glob("*/report.json"), reverse=True)[:25]:
        try:
            d = json.loads(rep.read_text(encoding="utf-8"))
            out.append({"id": d["id"], "filename": d["filename"], "created": d["created"],
                        "title": d["final"]["title"], "tone": d["final"]["tone"]})
        except (ValueError, KeyError):
            continue
    return jresp({"history": out})


@app.get("/api/jobs/<jid>/files/<path:name>")
def api_job_file(jid, name):
    if not JOB_ID_RE.match(jid):
        abort(404)
    base = RESULTS_DIR / secure_filename(jid)
    sub = "prnu" if name != "report.json" else ""
    return send_from_directory(base / sub, name, as_attachment=request.args.get("dl") == "1")


@app.errorhandler(413)
def too_big(_e):
    return jresp({"error": f"File is larger than {MAX_UPLOAD_MB} MB"}, 413)


if __name__ == "__main__":
    ff = fft_adapter.ensure_ffmpeg()
    fp_names = [p.stem for p in FINGERPRINT_DIR.glob("*.npy")]
    n_fp = len(fp_names)
    print("\n  Paths (edit config.py to change):")
    print(f"    fingerprints     : {FINGERPRINT_DIR}  ({n_fp} found)")
    print(f"    reference videos : {REFERENCE_DIR}")
    print(f"    ffmpeg           : {ff}" if ff else
          "    ffmpeg           : NOT FOUND -> FFT will fail. Set FFMPEG_PATH in config.py")
    ai_list = [n for n in fp_names if prnu_adapter.is_ai_reference(n, AI_REFS)]
    if ai_list:
        print(f"    AI reference sets: {', '.join(sorted(ai_list))}")
    if IGNORE_FPS:
        print(f"    ignored          : {', '.join(IGNORE_FPS)}")
    ign = {i.lower() for i in IGNORE_FPS}
    for grp in prnu_adapter.find_duplicates([n for n in fp_names if n.lower() not in ign]):
        print(f"    [!] duplicate fingerprints for one camera: {', '.join(grp)} -> results will be "
              f"'Ambiguous'. Add all but one to IGNORE_FINGERPRINTS in config.py")
    start_worker()
    host = os.environ.get("DVA_HOST", "127.0.0.1")
    port = int(os.environ.get("DVA_PORT", "5000"))
    print(f"\n  DVA web app running at http://{host}:{port}\n")
    app.run(host=host, port=port, debug=False, threaded=True, use_reloader=False)
