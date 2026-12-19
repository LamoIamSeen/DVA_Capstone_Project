"""
PRNU adapter — runs the team's PRNU pipeline (src/*, prnu/*) the same way
main.py does, but for a single uploaded video:

  1. load every saved camera fingerprint from data/fingerprints
  2. group fingerprints by resolution, run VideoAnalyzer.analyze_multiple per group
  3. consolidate_multi_group_analysis -> ranking, score gap, attribution verdict
  4. Evaluator writes the per-camera PCE charts and the ranking report

status values:
    authentic     attribution MATCH: sensor noise matches a real reference camera
    ai_reference_match  attribution MATCH, but to a fingerprint built from AI videos
    ambiguous     above threshold but two cameras are too close to tell apart
    no_match      no reference camera passed the threshold / majority vote
    unavailable   no fingerprints have been built yet
    error         analysis failed

Also exposes list_cameras() and build_fingerprints() for the fingerprint manager.
"""
import json
import logging
import re
import time
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

logger = logging.getLogger("DVA.PRNU")

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}
DEFAULT_PCE_THRESHOLD = 45.0      # same as main.py
DEFAULT_MAX_FRAMES = 200          # same as main.py
DEFAULT_SKIP_FRAMES = 15          # same as main.py
REF_MAX_FRAMES = 200              # main.py fingerprint build settings
REF_SKIP_FRAMES = 10


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _find_videos(folder: Path) -> list:
    """Same discovery rule as main.py."""
    seen, out = set(), []
    if not folder.exists():
        return out
    for f in sorted(folder.iterdir()):
        if f.is_file() and f.suffix.lower() in VIDEO_EXTS and f.name.lower() not in seen:
            seen.add(f.name.lower())
            out.append(f)
    return out


def _display_shape(video: Path) -> Optional[tuple]:
    """(height, width) after applying rotation metadata, as main.py does."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return None
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rot = int(cap.get(cv2.CAP_PROP_ORIENTATION_META))
    cap.release()
    if rot in (90, 270):
        w, h = h, w
    return (h, w)


def infer_claimed_camera(video_name: str, candidates: list) -> Optional[str]:
    """main.py's filename rule: longest camera name contained in the file name."""
    clean_vid = re.sub(r"[^a-zA-Z0-9]", "", video_name).lower()
    best, longest = None, 0
    for cam in candidates:
        clean_cam = re.sub(r"[^a-zA-Z0-9]", "", cam).lower()
        if clean_cam and clean_cam in clean_vid and len(clean_cam) > longest:
            best, longest = cam, len(clean_cam)
    return best


class _ProgressTap(logging.Handler):
    """Turns the PRNU modules' own log lines into progress updates."""

    RX_FRAMES = re.compile(r"(?:saved: (\d+)|Reusing (\d+) cached frames)")
    RX_FRAME = re.compile(r"Frame (\d+) —")

    def __init__(self, cb: Callable, n_groups: int):
        super().__init__(level=logging.DEBUG)
        self.cb, self.n_groups = cb, max(1, n_groups)
        self.group, self.total, self.last = 0, 0, -1

    def next_group(self, i):
        self.group, self.total, self.last = i, 0, -1

    def emit(self, record):
        try:
            msg = record.getMessage()
        except Exception:
            return
        m = self.RX_FRAMES.search(msg)
        if m:
            self.total = int(m.group(1) or m.group(2))
            self.cb(f"{self.total} frames ready, correlating with fingerprints", self._frac(0))
            return
        m = self.RX_FRAME.search(msg)
        if m and self.total:
            i = int(m.group(1))
            if i != self.last:
                self.last = i
                self.cb(f"Frame {i + 1}/{self.total}", self._frac((i + 1) / self.total))
            return
        if record.levelno >= logging.INFO and record.name in ("VideoProcessor", "FingerprintBuilder"):
            self.cb(msg, None)

    def _frac(self, inner):
        return (self.group + inner) / self.n_groups


def _noop(*_a, **_k):
    pass


def is_ai_reference(name: str, setting="auto") -> bool:
    """True for fingerprints built from AI videos (see config.AI_REFERENCE_CAMERAS)."""
    if isinstance(setting, (list, tuple, set)):
        return name.lower() in {str(x).lower() for x in setting}
    if setting == "auto":
        return "ai" in re.split(r"[^a-z0-9]+", name.lower())
    return False


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def find_duplicates(names) -> list:
    """Groups of fingerprint names that normalise to the same camera."""
    groups = {}
    for n in names:
        groups.setdefault(_norm(n), []).append(n)
    return [g for g in groups.values() if len(g) > 1]


# ─── Fingerprint manager ─────────────────────────────────────────────────────

def list_cameras(reference_dir: str, fingerprints_dir: str, ai_refs="auto", ignore=()) -> list:
    ref_root, fp_root = Path(reference_dir), Path(fingerprints_dir)
    cams = {}
    if ref_root.exists():
        for sub in sorted(ref_root.iterdir()):
            if sub.is_dir():
                vids = _find_videos(sub)
                if vids:
                    cams[sub.name] = {"name": sub.name, "reference_videos": len(vids), "fingerprint": None}
    if fp_root.exists():
        for npy in sorted(fp_root.glob("*.npy")):
            meta_file = npy.with_suffix(".json")
            meta = {}
            if meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except ValueError:
                    pass
            cams.setdefault(npy.stem, {"name": npy.stem, "reference_videos": 0, "fingerprint": None})
            cams[npy.stem]["fingerprint"] = {
                "shape": meta.get("fingerprint_shape"),
                "has_checksum": bool(meta.get("checksum_sha256")),
                "size_mb": round(npy.stat().st_size / 1e6, 1),
            }
    ignored = {i.lower() for i in ignore}
    for c in cams.values():
        c["ai_reference"] = is_ai_reference(c["name"], ai_refs)
        c["ignored"] = c["name"].lower() in ignored
    return sorted(cams.values(), key=lambda c: c["name"].lower())


def build_fingerprints(reference_dir: str, fingerprints_dir: str, frames_dir: str,
                       rebuild: bool = False, progress: Callable = None) -> dict:
    """main.py Step 2: build (or validate) one fingerprint per camera folder."""
    from src.fingerprint_builder import FingerprintBuilder, FingerprintError

    progress = progress or _noop
    ref_root = Path(reference_dir)
    cams = {s.name: _find_videos(s) for s in sorted(ref_root.iterdir()) if s.is_dir()} if ref_root.exists() else {}
    cams = {k: v for k, v in cams.items() if v}
    report = {"built": [], "kept": [], "failed": {}}

    for i, (cam, vids) in enumerate(cams.items()):
        progress(f"[{i + 1}/{len(cams)}] {cam}", i / max(1, len(cams)))
        shape = _display_shape(vids[0])
        if shape is None:
            report["failed"][cam] = f"cannot open {vids[0].name}"
            continue
        builder = FingerprintBuilder(frames_dir=frames_dir, frame_size=shape)

        if not rebuild and (Path(fingerprints_dir) / f"{cam}.npy").exists():
            try:
                fp = builder.load(cam, fingerprints_dir)
                if tuple(fp.shape) == shape:
                    report["kept"].append(cam)
                    continue
                progress(f"{cam}: resolution changed, rebuilding", None)
            except Exception as e:
                progress(f"{cam}: saved fingerprint unusable ({e}), rebuilding", None)

        try:
            progress(f"Building fingerprint for {cam} from {len(vids)} video(s)…", None)
            fp = builder.build_from_videos([str(v) for v in vids], cam,
                                           max_frames_per_video=REF_MAX_FRAMES, skip_frames=REF_SKIP_FRAMES)
            builder.save(fp, cam, fingerprints_dir)
            report["built"].append(cam)
        except (FingerprintError, Exception) as e:
            report["failed"][cam] = str(e)

    progress("Done", 1.0)
    return report


# ─── Analysis ────────────────────────────────────────────────────────────────

def analyze(video_path: str, options: dict = None) -> dict:
    options = options or {}
    t0 = time.time()
    progress = options.get("progress") or _noop
    fp_dir = options.get("fingerprints_dir", "data/fingerprints")
    frames_dir = options.get("frames_dir", "data/frames/test")
    results_dir = options.get("results_dir")
    threshold = float(options.get("pce_threshold", DEFAULT_PCE_THRESHOLD))
    max_frames = int(options.get("max_frames", DEFAULT_MAX_FRAMES))
    skip_frames = int(options.get("skip_frames", DEFAULT_SKIP_FRAMES))
    display_name = options.get("display_name") or Path(video_path).name
    ai_refs = options.get("ai_reference_cameras", "auto")
    ignored = {str(i).lower() for i in options.get("ignore_fingerprints", ())}

    try:
        from src.fingerprint_builder import FingerprintBuilder
        from src.video_analyzer import VideoAnalyzer, VideoAnalyzerError, consolidate_multi_group_analysis
        from src.evaluator import Evaluator
    except ImportError as e:
        return _out("error", 0.0, "PRNU modules could not be loaded", {}, str(e), t0)

    # 1. Load fingerprints (checksum verified by FingerprintBuilder.load)
    fingerprints, load_errors = {}, {}
    loader = FingerprintBuilder(frames_dir=frames_dir)
    for npy in sorted(Path(fp_dir).glob("*.npy")):
        if npy.stem.lower() in ignored:
            continue
        try:
            fingerprints[npy.stem] = loader.load(npy.stem, fp_dir)
        except Exception as e:
            load_errors[npy.stem] = str(e)
    if not fingerprints:
        return _out("unavailable", 0.0,
                    "No camera fingerprints yet. Add reference videos and build fingerprints first.",
                    {"load_errors": load_errors}, None, t0)

    claimed = options.get("claimed_camera") or None
    claimed_source = "user" if claimed else None
    if not claimed:
        claimed = infer_claimed_camera(display_name, [c for c in fingerprints if not is_ai_reference(c, ai_refs)])
        claimed_source = "filename" if claimed else None

    # 2. Group by resolution and correlate
    groups = {}
    for cam, fp in fingerprints.items():
        groups.setdefault(tuple(fp.shape), {})[cam] = fp

    tap = _ProgressTap(progress, len(groups))
    tapped = [logging.getLogger(n) for n in ("VideoAnalyzer", "VideoProcessor", "FingerprintBuilder")]
    va_logger = tapped[0]
    old_level = va_logger.level
    va_logger.setLevel(logging.DEBUG)  # per-frame PCE lines drive the progress bar
    for lg in tapped:
        lg.addHandler(tap)

    all_results, group_errors = {}, {}
    try:
        for gi, (shape, cams) in enumerate(groups.items()):
            tap.next_group(gi)
            progress(f"Resolution group {shape[1]}x{shape[0]}: {len(cams)} camera(s)", gi / len(groups))
            analyzer = VideoAnalyzer(frames_dir=frames_dir, frame_size=shape, pce_threshold=threshold)
            try:
                comp = analyzer.analyze_multiple(video_path=video_path, fingerprints=cams,
                                                 max_frames=max_frames, skip_frames=skip_frames,
                                                 claimed_camera=claimed)
                for cam, summary in comp["all_results"].items():
                    all_results[cam] = {"video_path": str(Path(video_path).resolve()),
                                        "video_name": display_name, **summary}
            except VideoAnalyzerError as e:
                group_errors[f"{shape[1]}x{shape[0]}"] = str(e)
    finally:
        for lg in tapped:
            lg.removeHandler(tap)
        va_logger.setLevel(old_level)

    if not all_results:
        return _out("error", 0.0, "No comparison could be computed",
                    {"group_errors": group_errors}, "; ".join(group_errors.values()) or "unknown", t0)

    # 3. Consolidate across groups (main.py step 3)
    progress("Ranking candidate cameras", 0.98)
    cons = consolidate_multi_group_analysis(video_name=display_name, all_camera_results=all_results,
                                            pce_threshold=threshold, claimed_camera=claimed)

    # 4. Evaluator artifacts (PNG per camera + ranking TXT/PNG)
    artifacts = []
    if results_dir:
        try:
            ev = Evaluator(base_dir=results_dir, run_label="prnu")
            for res in all_results.values():
                ev.save_result(res, save_txt=False)
            ev.save_ranking_report(video_name=Path(display_name).stem, ranking_summary=cons)
            artifacts = sorted(p.name for p in ev.run_dir.iterdir() if p.is_file())
        except Exception as e:
            logger.warning("Evaluator artifacts failed: %s", e)

    status = {"MATCH": "authentic", "AMBIGUOUS": "ambiguous"}.get(cons["attribution_status"], "no_match")
    best_is_ai = is_ai_reference(cons["best_match"], ai_refs)
    if status == "authentic" and best_is_ai:
        status = "ai_reference_match"
        verdict = f"Noise pattern matches the AI reference set '{cons['best_match']}', not a real camera"
    elif status == "authentic":
        verdict = f"Sensor noise matches '{cons['best_match']}'"
    elif status == "ambiguous":
        verdict = f"Above threshold, but '{cons['best_match']}' and '{cons['second_match']}' are too close to separate"
    else:
        verdict = "Sensor noise does not match any reference camera"

    ranked = [{"camera": cam, "ai_reference": is_ai_reference(cam, ai_refs), **{k: v for k, v in d.items()
                                 if k not in ("cc_scores", "frame_details", "video_path")}}
              for cam, d in cons["ranked_results"]]
    details = {
        "attribution_status": cons["attribution_status"],
        "best_is_ai_reference": best_is_ai,
        "ai_references": [c for c in fingerprints if is_ai_reference(c, ai_refs)],
        "ignored_fingerprints": sorted(ignored),
        "attribution_verdict": cons["attribution_verdict"],
        "authenticity_score": cons["authenticity_score"],
        "authenticity_verdict": cons["authenticity_verdict"],
        "best_match": cons["best_match"],
        "best_score": cons["best_score"],
        "second_match": cons["second_match"],
        "second_score": cons["second_score"],
        "score_gap": cons["score_gap"],
        "gap_strength": cons["gap_strength"],
        "pce_threshold": threshold,
        "claimed_camera": claimed,
        "claimed_source": claimed_source,
        "claimed_test": cons["claimed_test"],
        "ranked": ranked,
        "cameras_compared": len(all_results),
        "group_errors": group_errors,
        "load_errors": load_errors,
        "artifacts": artifacts,
        "settings": {"max_frames": max_frames, "skip_frames": skip_frames},
    }
    return _out(status, cons["authenticity_score"] / 100.0, verdict, details, None, t0)


def _out(status, conf, verdict, details, error, t0):
    return {
        "module": "prnu",
        "status": status,
        "confidence": round(float(conf), 3),
        "verdict": verdict,
        "details": details,
        "error": error,
        "elapsed_s": round(time.time() - t0, 2),
    }
