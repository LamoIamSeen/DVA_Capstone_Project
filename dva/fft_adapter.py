"""
FFT adapter — wraps modules/fft_detect.py (the team's fft_detect_tool.py, unchanged).

status values:
    ai_generated     slope below the cutoff
    authentic        slope above the cutoff
    inconclusive     the clip has a hard cut
    not_applicable   clip outside 23-31 fps, < 480 px short side, or < ~4.3 s
    error            ffmpeg / decode failure

The FFT signal is weak (~65% on unseen generators), so confidence is capped
at 0.65 and scaled by how far the slope sits from the cutoff.
"""
import glob
import logging
import os
import shutil
import time

logger = logging.getLogger("DVA.FFT")

TOOL_ACCURACY = 0.65


def ensure_ffmpeg():
    """
    fft_detect.py calls plain "ffmpeg", so it must be on PATH. If it is not,
    look in FFMPEG_PATH and the usual Windows install folders and add the one
    found to PATH for this process. Returns the ffmpeg path or None.
    """
    exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    forced = os.environ.get("FFMPEG_PATH", "")          # set from config.py: always wins
    if forced:
        f = os.path.join(forced, exe) if os.path.isdir(forced) else forced
        if os.path.isfile(f):
            d = os.path.dirname(os.path.abspath(f))
            if not os.environ.get("PATH", "").startswith(d + os.pathsep):
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            return os.path.abspath(f)
        logger.warning("FFMPEG_PATH in config.py does not exist: %s", forced)
    found = shutil.which("ffmpeg")
    if found:
        return found
    la = os.environ.get("LOCALAPPDATA", "")
    candidates = []
    candidates += glob.glob(os.path.join(la, "Microsoft", "WinGet", "Links", "ffmpeg.exe"))
    candidates += glob.glob(os.path.join(la, "Microsoft", "WinGet", "Packages", "*FFmpeg*", "*", "bin", "ffmpeg.exe"))
    candidates += [r"C:\ffmpeg\bin\ffmpeg.exe", r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
                   r"C:\ProgramData\chocolatey\bin\ffmpeg.exe", os.path.expanduser(r"~\scoop\shims\ffmpeg.exe")]
    for c in candidates:
        if c and os.path.isdir(c):
            c = os.path.join(c, "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        if c and os.path.isfile(c):
            os.environ["PATH"] = os.path.dirname(c) + os.pathsep + os.environ.get("PATH", "")
            logger.info("Using ffmpeg at %s", c)
            return c
    return None


def analyze(video_path: str, options: dict = None) -> dict:
    options = options or {}
    t0 = time.time()
    if not ensure_ffmpeg():
        return _out("error", 0.0, "ffmpeg not found",
                    {}, "ffmpeg is not installed or not on PATH. Install it (winget install ffmpeg), "
                        "then close and reopen the terminal, or set FFMPEG_PATH to the folder with ffmpeg.exe.", t0)
    try:
        from modules.fft_detect import detect
    except ImportError as e:
        return _out("error", 0.0, "FFT module could not be loaded", {}, str(e), t0)

    try:
        r = detect(video_path)
    except ValueError as e:  # clip rejected by the tool's own checks
        msg = str(e).split(": ", 1)[-1]
        return _out("not_applicable", 0.0, f"Clip cannot be analyzed: {msg}", {"reason": msg}, None, t0)
    except Exception as e:
        logger.exception("FFT detect crashed")
        return _out("error", 0.0, "FFT analysis failed", {}, str(e), t0)

    slope, th = r["slope"], r["threshold"]
    margin = slope - th
    details = {
        "label": r["label"],
        "slope": slope,
        "threshold": th,
        "margin": margin,
        "tool_accuracy": TOOL_ACCURACY,
        "note": "Weak, unconfirmed signal (~65% on unseen generators). "
                "Resolution may be a confound in the training data.",
    }
    if r["label"] == "INCONCLUSIVE":
        return _out("inconclusive", 0.0, "Hard cut detected in the clip; FFT result withheld", details, None, t0)

    # 0.5 at the cutoff, rising to TOOL_ACCURACY when |margin| >= 0.1
    conf = 0.5 + (TOOL_ACCURACY - 0.5) * min(1.0, abs(margin) / 0.1)
    if r["label"] == "AI":
        return _out("ai_generated", conf, f"Spectral slope {slope:.3f} is below cutoff {th:.3f} (leans AI)", details, None, t0)
    return _out("authentic", conf, f"Spectral slope {slope:.3f} is above cutoff {th:.3f} (leans real)", details, None, t0)


def _out(status, conf, verdict, details, error, t0):
    return {
        "module": "fft",
        "status": status,
        "confidence": round(conf, 3),
        "verdict": verdict,
        "details": details,
        "error": error,
        "elapsed_s": round(time.time() - t0, 2),
    }
