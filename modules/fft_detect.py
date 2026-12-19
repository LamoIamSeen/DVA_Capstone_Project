"""
fft_detect.py - check ONE video. Nothing else.

  python fft_detect.py clip.mp4 [more.mp4 ...]
  from fft_detect import detect;  detect("clip.mp4") -> {"label": "AI"|"REAL"|"INCONCLUSIVE", "slope": ..., "threshold": ...}

How it decides: it measures the clip's `slope` (slope of the FFT spectrum of the fine image noise) and compares it
with ONE saved cutoff. AI clips tend to have a lower slope. It does not look at any other video.

Accuracy: about 65% on AI generators it had never seen (range roughly 55-70%). Weak, unconfirmed signal:
most real clips in the test data were 1080p and most AI clips were smaller, so resolution is not ruled out.
Clips with a hard cut come back INCONCLUSIVE. Clips outside 23-31 fps, under 480 px short side, or under
~4.3 s are rejected with the reason.

The cutoff: read from fft_final_rule.json (written by fft_final.py) if that file sits next to this one,
otherwise the built-in value below, fitted on the 147 single-shot clips of the WasItAIGenerated public split.
"""
import os, sys, json, subprocess, tempfile
import cv2, numpy as np

# == settings (identical to fft_final.py, so the numbers match) ===================
RULE_FILE   = "fft_final_rule.json"
DEFAULT_RULE = {"threshold": -0.3787, "sign": -1}      # AI if sign * (slope - threshold) > 0  -> AI if slope < -0.3787
STD_CRF, SHORT_SIDE, PRE_SHORT = 23, 480, 720
START_S, WINDOW_S = 0.5, 4.0
MIN_FPS, MAX_FPS = 23.0, 31.0
CROP, MAX_FRAMES, RESID_SIGMA = 384, 60, 2.0
CUT_MIN_JUMP, CUT_RATIO = 0.04, 6.0
# ================================================================================

def check_clip(path):
    """None if the clip can be analyzed, otherwise the reason it cannot."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return "cannot be opened"
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if not (MIN_FPS <= fps <= MAX_FPS):
        return f"fps {fps:.1f} outside {MIN_FPS:g}-{MAX_FPS:g}"
    if min(w, h) < SHORT_SIDE:
        return f"short side {min(w, h)} < {SHORT_SIDE} (would need upscaling)"
    if n > 0 and n / fps < START_S + WINDOW_S - 0.2:
        return f"only {n / fps:.1f}s long"
    return None

def standardize(path, out):
    """Re-encode the analysis window with fixed settings (same for every clip) into `out`."""
    vf = (f"scale='if(gt(iw,ih),-2,min(iw,{PRE_SHORT}))':'if(gt(iw,ih),min(ih,{PRE_SHORT}),-2)':flags=area,"
          f"scale='if(gt(iw,ih),-2,{SHORT_SIDE})':'if(gt(iw,ih),{SHORT_SIDE},-2)':flags=area")
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", str(START_S), "-t", str(WINDOW_S), "-i", path,
           "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", vf, "-c:v", "libx264", "-preset", "veryfast",
           "-crf", str(STD_CRF), "-pix_fmt", "yuv420p", "-threads", "2", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.isfile(out) or os.path.getsize(out) == 0:
        raise RuntimeError("ffmpeg failed: " + (r.stderr.strip().splitlines() or ["?"])[-1])

def prep_frame(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    short = min(g.shape)
    if short > SHORT_SIDE:
        sc = SHORT_SIDE / short
        g = cv2.resize(g, (round(g.shape[1] * sc), round(g.shape[0] * sc)), interpolation=cv2.INTER_AREA)
    g = g.astype(np.float32) / 255.0
    h, w = g.shape
    n = min(CROP, h, w) // 2 * 2
    t, l = (h - n) // 2, (w - n) // 2
    return g[t:t+n, l:l+n]

def load_window(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open the file")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 5:
        raise RuntimeError(f"unusable frame rate ({fps})")
    want = int(round(WINDOW_S * fps))
    big, small = [], []
    while len(big) < want:
        ok, frame = cap.read()
        if not ok:
            break
        g = prep_frame(frame)
        big.append(g)
        n = g.shape[0] // 2
        small.append(cv2.resize(g, (n, n), interpolation=cv2.INTER_AREA))
    cap.release()
    if len(big) < int(2 * fps):
        raise RuntimeError(f"only {len(big) / fps:.1f}s of video decoded")
    n = min(f.shape[0] for f in big); m = min(f.shape[0] for f in small)
    return np.array([f[:n, :n] for f in big]), np.array([f[:m, :m] for f in small])

def spectrum_slope(frames):
    """Average noise-residual spectrum -> radial profile -> slope against log-frequency (mid band)."""
    n = frames.shape[1]
    win = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    S = np.zeros((n, n), np.float64)
    for f in frames:
        f = f - cv2.GaussianBlur(f, (0, 0), RESID_SIGMA)
        S += np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(f * win))))
    S /= len(frames)
    c = n // 2
    y, x = np.indices((n, n))
    r = np.sqrt((x - c) ** 2 + (y - c) ** 2).astype(int)
    prof = (np.bincount(r.ravel(), S.ravel()) / np.bincount(r.ravel()))[:c]
    fr = np.linspace(0, 1, len(prof))
    m = (fr >= 0.05) & (fr <= 0.6)
    return float(np.polyfit(np.log(fr[m]), prof[m], 1)[0])

def has_cut(V):
    d = np.abs(np.diff(V, axis=0)).mean(axis=(1, 2))
    return bool(d.max() > max(CUT_MIN_JUMP, CUT_RATIO * float(np.median(d))))

def load_rule():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), RULE_FILE)
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as fh:
            j = json.load(fh)
        return {"threshold": float(j["threshold"]), "sign": int(j["sign"])}
    return dict(DEFAULT_RULE)

def detect(video_path, rule=None):
    """Raises ValueError (with the reason) if the clip cannot be analyzed."""
    p = os.path.abspath(video_path)
    if not os.path.isfile(p):
        raise ValueError(f"{p}: file not found")
    why = check_clip(p)
    if why:
        raise ValueError(f"{os.path.basename(p)}: {why}")
    rule = rule or load_rule()
    with tempfile.TemporaryDirectory() as td:
        std = os.path.join(td, "std.mp4")
        standardize(p, std)
        big, small = load_window(std)
    idx = np.linspace(0, len(big) - 1, min(MAX_FRAMES, len(big))).astype(int)
    slope = spectrum_slope(big[idx])
    if has_cut(small):
        label = "INCONCLUSIVE"
    else:
        label = "AI" if rule["sign"] * (slope - rule["threshold"]) > 0 else "REAL"
    return {"label": label, "slope": slope, "threshold": rule["threshold"]}

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(0)
    for p_ in sys.argv[1:]:
        try:
            r_ = detect(p_)
            print(f"{os.path.basename(p_)}: {r_['label']}  (slope {r_['slope']:.3f}, cutoff {r_['threshold']:.3f})")
        except Exception as e:
            print(f"{os.path.basename(p_)}: cannot analyze - {e}")
