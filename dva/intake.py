# -*- coding: UTF-8 -*-
"""
intake.py — file check that runs on every upload BEFORE the three engines.

It answers three questions and stops the pipeline when the answer is "no":
  1. Is there anything in the file?             (0-byte / tiny files)
  2. Is it really a video?                     (magic bytes vs extension;
                                                 executables, archives, scripts
                                                 renamed to .mp4 are refused)
  3. Can the video actually be decoded?         (container walk + test decode)

A damaged header is reported separately from an empty file: the check scans
the body for video data ('mdat'/'moov' boxes, non-zero bytes) and says how
much is still there.

    check(path, original_name) -> {
        "status":  "passed" | "warning" | "rejected",
        "code":    PASSED | EMPTY_FILE | TOO_SMALL | DISGUISED_FILE | UNKNOWN_FORMAT |
                   HEADER_DAMAGED | TRUNCATED | NO_INDEX | UNDECODABLE | NO_VIDEO_STREAM,
        "title":   short headline for the UI,
        "reason":  plain-language explanation,
        "checks":  [{"name", "result": pass|warn|fail|skip, "detail"}],
        "facts":   {size_bytes, sha256, extension, container, ...},
    }
"""
import hashlib
import json
import logging
import math
import mmap
import os
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger("DVA.Intake")

MIN_BYTES = 1024            # smaller than this cannot hold a single video frame
PROBE_TIMEOUT_S = 20        # a hostile file must not hang the worker

# ── Signatures ───────────────────────────────────────────────────────────────
# Files that must never be accepted, whatever their extension says.
DANGEROUS = [
    (b"MZ", "Windows executable (.exe/.dll)"),
    (b"\x7fELF", "Linux executable (ELF)"),
    (b"\xcf\xfa\xed\xfe", "macOS executable (Mach-O)"),
    (b"\xfe\xed\xfa\xcf", "macOS executable (Mach-O)"),
    (b"\xca\xfe\xba\xbe", "macOS universal binary / Java class"),
    (b"PK\x03\x04", "ZIP archive (or .docx/.apk/.jar)"),
    (b"Rar!", "RAR archive"),
    (b"7z\xbc\xaf\x27\x1c", "7-Zip archive"),
    (b"\x1f\x8b", "GZIP archive"),
    (b"%PDF", "PDF document"),
    (b"#!", "script file"),
    (b"\xd0\xcf\x11\xe0", "Office/OLE document"),
]
TEXTISH = (b"<?php", b"<script", b"<html", b"<!doctype", b"<?xml", b"@echo", b"powershell", b"import ", b"function")

# ISO base media (MP4 / MOV / M4V) top-level box types
BMFF_TOP = {b"ftyp", b"moov", b"mdat", b"free", b"skip", b"wide", b"uuid", b"meta", b"pdin",
            b"moof", b"mfra", b"styp", b"sidx", b"ssix", b"emsg", b"prft", b"jumb", b"pnot", b"PICT"}
FAMILY = {".mp4": "bmff", ".mov": "bmff", ".m4v": "bmff", ".avi": "avi", ".mkv": "ebml", ".webm": "ebml"}
FAMILY_NAME = {"bmff": "MP4/MOV (ISO base media)", "avi": "AVI (RIFF)", "ebml": "Matroska/WebM", "ts": "MPEG transport stream"}


def _sniff(head: bytes):
    """Container family from the first bytes, or None."""
    if len(head) >= 12 and head[4:8] in BMFF_TOP:
        return "bmff"
    if head[:4] == b"RIFF" and head[8:12] in (b"AVI ", b"AVIX"):
        return "avi"
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return "ebml"
    if len(head) > 376 and head[0] == 0x47 and head[188] == 0x47 and head[376] == 0x47:
        return "ts"
    return None


def _dangerous(head: bytes):
    for sig, what in DANGEROUS:
        if head.startswith(sig):
            return what
    low = head[:512].lstrip().lower()
    for t in TEXTISH:
        if low.startswith(t):
            return "text / script file"
    return None


def _walk_bmff(mm, size):
    """Walk the top-level boxes. Returns (boxes, problem) where problem is None,
    'truncated' (a box runs past the end of the file) or 'garbage' (bytes that are not a box)."""
    boxes, off = [], 0
    while off + 8 <= size and len(boxes) < 64:
        n = int.from_bytes(mm[off:off + 4], "big")
        typ = bytes(mm[off + 4:off + 8])
        if n == 1 and off + 16 <= size:                       # 64-bit size
            n = int.from_bytes(mm[off + 8:off + 16], "big")
        elif n == 0:                                          # box runs to end of file
            n = size - off
        if typ not in BMFF_TOP or n < 8:
            return boxes, "garbage"
        boxes.append({"type": typ.decode("latin-1"), "offset": off, "size": n})
        if off + n > size:
            return boxes, "truncated"
        off += n
    return boxes, None


def _scan_body(mm, size):
    """For a file whose header is unreadable: is there still video data inside?"""
    found = {}
    for tag in (b"ftyp", b"moov", b"mdat", b"mvhd", b"avcC", b"hvcC", b"stsd", b"x264", b"x265", b"Lavc"):
        i = mm.find(tag, 0, min(size, 512 * 1024 * 1024))
        if i >= 0:
            found[tag.decode()] = i
    # share of non-zero bytes in 64 samples spread over the file
    step = max(1, size // 64)
    samples = b"".join(mm[o:o + 4096] for o in range(0, size, step))
    nonzero = sum(1 for b in samples if b) / max(1, len(samples))
    # bits per byte: compressed video is close to 8, text ~4-5, zero padding ~0
    counts = [0] * 256
    for b in samples:
        counts[b] += 1
    n = max(1, len(samples))
    entropy = -sum(c / n * math.log2(c / n) for c in counts if c)
    return found, nonzero, entropy


def _ffprobe():
    ff = shutil.which("ffprobe")
    if ff:
        return ff
    ffm = shutil.which("ffmpeg")         # fft_adapter.ensure_ffmpeg() puts ffmpeg's folder on PATH
    if ffm:
        cand = Path(ffm).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
        if cand.exists():
            return str(cand)
    return None


def _probe(path):
    """Decode test. ffprobe (with a timeout) when available, otherwise OpenCV."""
    ff = _ffprobe()
    if ff:
        try:
            p = subprocess.run([ff, "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
                                "-count_frames", "-read_intervals", "%+#5", "-select_streams", "v:0", str(path)],
                               capture_output=True, text=True, timeout=PROBE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return {"ok": False, "tool": "ffprobe", "error": f"probe timed out after {PROBE_TIMEOUT_S} s"}
        try:
            info = json.loads(p.stdout or "{}")
        except ValueError:
            info = {}
        streams = info.get("streams") or []
        if not streams:
            err = (p.stderr or "").strip().splitlines()
            return {"ok": False, "tool": "ffprobe", "no_stream": bool(info.get("format")),
                    "error": _clean(err[-1] if err else "no video stream", path)}
        s, fmt = streams[0], info.get("format") or {}
        decoded = int(s.get("nb_read_frames") or 0)
        num, _, den = (s.get("avg_frame_rate") or "0/1").partition("/")
        fps = float(num) / float(den) if float(den or 0) else 0.0
        return {"ok": decoded > 0, "tool": "ffprobe", "codec": s.get("codec_name"),
                "width": s.get("width"), "height": s.get("height"), "fps": round(fps, 2),
                "duration_s": round(float(fmt.get("duration") or s.get("duration") or 0), 2),
                "format": fmt.get("format_name"), "test_frames_decoded": decoded,
                "error": None if decoded else "the first frames could not be decoded"}
    try:
        import cv2
    except ImportError:
        return {"ok": True, "tool": None, "error": None, "skipped": True}
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return {"ok": False, "tool": "opencv", "error": "cannot be opened"}
        ok, frame = cap.read()
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        return {"ok": bool(ok), "tool": "opencv", "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), "fps": round(fps, 2),
                "duration_s": round(n / fps, 2) if fps else 0, "test_frames_decoded": int(bool(ok)),
                "error": None if ok else "the first frame could not be decoded"}
    finally:
        cap.release()


def _clean(msg, path):
    """Never show server paths to the browser."""
    p = str(path)
    return (msg or "").replace(p, Path(p).name).replace(str(Path(p).parent) + os.sep, "")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _mb(n):
    return f"{n / 1e6:.2f} MB" if n >= 1e5 else f"{n:,} bytes"


def check(path, original_name=None):
    path = Path(path)
    name = original_name or path.name
    ext = Path(name).suffix.lower()
    size = path.stat().st_size
    checks, facts = [], {"size_bytes": size, "extension": ext, "filename": name}

    def out(status, code, title, reason):
        return {"status": status, "code": code, "title": title, "reason": reason, "checks": checks, "facts": facts}

    # 1 ─ anything in it?
    if size == 0:
        checks.append({"name": "File size", "result": "fail", "detail": "0 bytes"})
        return out("rejected", "EMPTY_FILE", "Empty file (0 bytes)",
                   "The upload contains no data at all. It was probably not saved or not copied correctly. "
                   "Nothing can be analyzed; please upload the original video again.")
    facts["sha256"] = _sha256(path)
    if size < MIN_BYTES:
        checks.append({"name": "File size", "result": "fail", "detail": _mb(size)})
        return out("rejected", "TOO_SMALL", f"File too small ({size} bytes)",
                   f"A video needs at least {MIN_BYTES} bytes to hold even one frame. This file is a stub or a fragment.")
    checks.append({"name": "File size", "result": "pass", "detail": _mb(size)})

    with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        head = bytes(mm[:4096])

        # 2 ─ is it really a video?
        bad = _dangerous(head)
        if bad:
            checks.append({"name": "File type", "result": "fail", "detail": f"content is a {bad}, named '{ext}'"})
            facts["container"] = bad
            return out("rejected", "DISGUISED_FILE", "Not a video: file type does not match its name",
                       f"The file is named '{ext}' but its content is a {bad}. It was refused and nothing was run on it.")

        fam = _sniff(head)
        expected = FAMILY.get(ext)
        facts["container"] = FAMILY_NAME.get(fam, "unrecognized")
        boxes, problem = ([], None)
        if fam == "bmff":
            boxes, problem = _walk_bmff(mm, size)
            facts["boxes"] = [b["type"] for b in boxes]

        if fam is None:
            # header unreadable: empty-looking vs damaged-with-data-inside
            found, nonzero, entropy = _scan_body(mm, size)
            facts.update({"data_markers": found, "nonzero_share": round(nonzero, 3), "entropy_bits_per_byte": round(entropy, 2)})
            checks.append({"name": "File type", "result": "fail", "detail": "start of file matches no video format"})
            if nonzero < 0.02:
                checks.append({"name": "Content", "result": "fail", "detail": "file is almost entirely zero bytes"})
                return out("rejected", "EMPTY_FILE", f"No video data ({_mb(size)} of zeros)",
                           "The file has a size but almost every byte is zero, so it holds no video. "
                           "This usually happens when a copy or download was interrupted before any data was written.")
            if found or (expected and entropy >= 7.5):
                where = ", ".join(f"'{k}' at byte {v:,}" for k, v in found.items())
                evidence = (f"video markers found: {where}" if found else
                            f"{entropy:.2f} bits/byte, the density of compressed video")
                checks.append({"name": "Content", "result": "warn", "detail": f"data still present ({evidence})"})
                return out("rejected", "HEADER_DAMAGED", "Corrupted: header destroyed, video data still inside",
                           f"The start of the file (its header) is damaged, so no player or engine can open it. "
                           f"The rest of the file is still there: {_mb(size)} of data ({evidence}). "
                           f"So the file is corrupted, not empty. A repair tool given a healthy video from the same "
                           f"camera may recover it; upload the repaired file to analyze it.")
            checks.append({"name": "Content", "result": "fail", "detail": f"{nonzero:.0%} non-zero bytes, no video markers"})
            return out("rejected", "UNKNOWN_FORMAT", "Not a recognized video",
                       f"The file has data ({_mb(size)}) but none of it looks like a supported video "
                       f"(MP4, MOV, M4V, AVI, MKV, WebM). It may be badly corrupted, encrypted or another kind of file.")

        if expected and fam != expected and not (fam == "bmff" and expected == "bmff"):
            checks.append({"name": "File type", "result": "warn",
                           "detail": f"content is {FAMILY_NAME[fam]}, extension says {ext}"})
        else:
            checks.append({"name": "File type", "result": "pass", "detail": FAMILY_NAME[fam]})

        warnings = []
        if fam == "bmff":
            types = {b["type"] for b in boxes}
            if problem == "truncated":
                warnings.append(("TRUNCATED", f"the '{boxes[-1]['type']}' section runs past the end of the file "
                                              f"and the file stops at {_mb(size)}, so it was cut off"))
            elif problem == "garbage":
                warnings.append(("TRUNCATED", f"unreadable bytes after the '{boxes[-1]['type'] if boxes else '?'}' section"))
            if "moov" not in types and "moof" not in types:
                checks.append({"name": "Structure", "result": "fail",
                               "detail": "index ('moov') missing" + (f"; {warnings[0][1]}" if warnings else "")})
                return out("rejected", "NO_INDEX", "Corrupted: video index missing",
                           f"The video data is there ({_mb(size)}) but the index that tells a player where each frame "
                           f"is ('moov') is missing, usually because the recording or copy was cut off. "
                           f"No engine can read the frames without it.")
        checks.append({"name": "Structure", "result": "warn" if warnings else "pass",
                       "detail": warnings[0][1] if warnings else (" · ".join(facts.get("boxes", [])) or "ok")})

    # 3 ─ can it be decoded?
    pr = _probe(path)
    facts.update({k: v for k, v in pr.items() if k not in ("ok", "error", "skipped", "no_stream")})
    if pr.get("skipped"):
        checks.append({"name": "Decode test", "result": "skip", "detail": "no ffprobe or OpenCV available"})
    elif not pr["ok"]:
        checks.append({"name": "Decode test", "result": "fail", "detail": _clean(pr.get("error"), path)})
        if pr.get("no_stream"):
            return out("rejected", "NO_VIDEO_STREAM", "No video track",
                       "The container opens, but it holds no video track (audio-only or empty container).")
        return out("rejected", "UNDECODABLE", "Corrupted: frames cannot be decoded",
                   f"The file looks like a video, but its frames cannot be decoded ({_clean(pr.get('error'), path)}).")
    else:
        dims = f"{pr.get('width')}×{pr.get('height')}" if pr.get("width") else ""
        detail = " · ".join(x for x in (pr.get("codec"), dims, f"{pr.get('fps')} fps" if pr.get("fps") else "",
                                        f"{pr.get('duration_s')} s" if pr.get("duration_s") else "") if x)
        checks.append({"name": "Decode test", "result": "pass", "detail": detail or "first frames decoded"})

    if warnings:
        return out("warning", warnings[0][0], "Damaged file: analyzing what can be read",
                   f"The file is partly damaged: {warnings[0][1]}. Only the readable part was analyzed, "
                   f"so the results describe that part and are less reliable.")
    if any(c["result"] == "warn" for c in checks):
        return out("warning", "PASSED", "File accepted with a note",
                   "The video can be read, but its extension does not match its real format.")
    return out("passed", "PASSED", "File check passed", "The file is a readable video.")


def clean_error(msg, *paths):
    """Strip server paths from an engine error and drop repeated parts."""
    if not msg:
        return msg
    for p in paths:
        if p:
            msg = _clean(msg, p)
    seen, parts = set(), []
    for part in (x.strip() for x in msg.split(";")):
        if part and part not in seen:
            seen.add(part)
            parts.append(part)
    return "; ".join(parts)
