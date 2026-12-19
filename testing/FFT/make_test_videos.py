"""
make_test_videos.py - make the edge-case test files for D.V.A from one real video.

    python make_test_videos.py <input video> [output folder]

Example (Windows):
    python make_test_videos.py "C:\\videos\\iPhone_15_held.mov" testdata\\edge

Creates, from the input (the input itself is never changed):
    1. <name>_nometa.mp4          all metadata removed, video stream untouched   (TC-13)
    2. <name>_compressed_high.mp4 very strong compression (CRF 40)              (TC-15)
       <name>_compressed_whatsapp.mp4  WhatsApp-like compression (720p, CRF 30)
       <name>_lossless.mkv        uncompressed-quality copy (lossless H.264, no quality lost)
       <name>_raw_3s.avi          truly uncompressed raw frames, first 3 s only (raw is huge)
    3. <name>_empty.mp4           0-byte file                                     (TC-16)
    4. <name>_corrupt_truncated.mp4   only the first third of the file          (TC-11)
       <name>_corrupt_body.mp4        header intact, bytes in the middle scrambled
       <name>_corrupt_header.mp4      first 4 KB of the file overwritten

Needs ffmpeg and ffprobe on PATH (or set FFMPEG below).
"""
import os
import random
import shutil
import subprocess
import sys

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError((r.stderr.strip().splitlines() or ["ffmpeg failed"])[-1])


def probe(path):
    """Short description of a file: codec, size, fps, duration, metadata tags."""
    try:
        r = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=codec_name,width,height,avg_frame_rate:format=duration:format_tags",
                            "-of", "default=nw=1", path], capture_output=True, text=True, timeout=60)
        lines = [l for l in r.stdout.splitlines() if l.strip()]
        tags = [l for l in lines if l.startswith("TAG:")]
        info = {k: v for k, v in (l.split("=", 1) for l in lines if "=" in l and not l.startswith("TAG:"))}
        return (f"{info.get('codec_name', '?')} {info.get('width', '?')}x{info.get('height', '?')}, "
                f"{info.get('avg_frame_rate', '?')} fps, {float(info.get('duration', 0) or 0):.1f} s, "
                f"{len(tags)} metadata tag(s)")
    except Exception:
        return "could not be read (expected for broken files)"


def size_mb(path):
    return os.path.getsize(path) / 1e6


# ── 1. remove all metadata ─────────────────────────────────────────────────────
def strip_metadata(src, dst):
    """Copy the video stream bit-for-bit, drop every tag, chapter, audio/data stream and C2PA box.

    ffprobe still shows a few fields afterwards (language=und, handler_name=VideoHandler,
    vendor_id, major_brand...). Those are default values the MP4 format writes into every
    file; they say nothing about the camera, place, time or creator.
    """
    run([FFMPEG, "-v", "error", "-y", "-i", src,
         "-map", "0:v:0", "-c", "copy",          # video only, no re-encoding (PRNU noise kept)
         "-map_metadata", "-1", "-map_chapters", "-1",
         "-metadata:s:v:0", "rotate=",           # clear the rotation tag too
         "-metadata:s:v:0", "handler_name=",     # clear stream labels
         "-metadata:s:v:0", "language=",
         "-fflags", "+bitexact", "-flags:v", "+bitexact",
         dst])


# ── 2. compression ─────────────────────────────────────────────────────────────
def compress_high(src, dst):
    """Very strong compression at the original resolution (CRF 40: heavy blocking and smoothing)."""
    run([FFMPEG, "-v", "error", "-y", "-i", src, "-map", "0:v:0", "-an",
         "-c:v", "libx264", "-preset", "medium", "-crf", "40", "-pix_fmt", "yuv420p", dst])


def compress_whatsapp(src, dst):
    """Roughly what messaging apps do: drop metadata, downscale to 720p and compress (CRF 30)."""
    run([FFMPEG, "-v", "error", "-y", "-i", src, "-map", "0:v:0", "-an", "-map_metadata", "-1",
         "-vf", "scale='if(gt(iw,ih),-2,720)':'if(gt(iw,ih),720,-2)'",
         "-c:v", "libx264", "-preset", "medium", "-crf", "30", "-pix_fmt", "yuv420p", dst])


def lossless(src, dst):
    """Re-encode with no quality loss (lossless H.264). Bigger file, identical pixels."""
    run([FFMPEG, "-v", "error", "-y", "-i", src, "-map", "0:v:0", "-an",
         "-c:v", "libx264", "-preset", "veryfast", "-qp", "0", "-pix_fmt", "yuv420p", dst])


def raw_uncompressed(src, dst, seconds=3):
    """Truly uncompressed frames (rawvideo in AVI). About 180 MB per 3 s at 1080p, so it is kept short."""
    run([FFMPEG, "-v", "error", "-y", "-i", src, "-map", "0:v:0", "-an", "-t", str(seconds),
         "-c:v", "rawvideo", "-pix_fmt", "yuv420p", dst])


# ── 3. 0-byte file ─────────────────────────────────────────────────────────────
def empty_file(dst):
    open(dst, "wb").close()


# ── 4. corrupted videos ────────────────────────────────────────────────────────
def corrupt_truncated(src, dst):
    """Keep only the first third of the file (an interrupted download or copy)."""
    data = open(src, "rb").read()
    open(dst, "wb").write(data[: len(data) // 3])


def corrupt_body(src, dst, seed=42):
    """Header intact, 200 random 512-byte blocks in the middle 80% replaced with random bytes."""
    data = bytearray(open(src, "rb").read())
    rng = random.Random(seed)
    lo, hi = int(len(data) * 0.1), int(len(data) * 0.9) - 512
    for _ in range(200):
        i = rng.randint(lo, hi)
        data[i:i + 512] = bytes(rng.getrandbits(8) for _ in range(512))
    open(dst, "wb").write(data)


def corrupt_header(src, dst, seed=7):
    """First 4 KB overwritten: the container header can no longer be read."""
    data = bytearray(open(src, "rb").read())
    rng = random.Random(seed)
    data[:4096] = bytes(rng.getrandbits(8) for _ in range(min(4096, len(data))))
    open(dst, "wb").write(data)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    src = os.path.abspath(sys.argv[1])
    if not os.path.isfile(src):
        sys.exit(f"Input not found: {src}")
    out = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(os.path.dirname(src), "edge_cases")
    os.makedirs(out, exist_ok=True)
    if not shutil.which(FFMPEG) and not os.path.isfile(FFMPEG):
        sys.exit("ffmpeg not found. Install it or set FFMPEG at the top of this script.")

    name = os.path.splitext(os.path.basename(src))[0]
    P = lambda suffix: os.path.join(out, f"{name}_{suffix}")

    jobs = [
        ("1  metadata removed",          P("nometa.mp4"),               lambda d: strip_metadata(src, d)),
        ("2a high compression (CRF 40)", P("compressed_high.mp4"),      lambda d: compress_high(src, d)),
        ("2b WhatsApp-like (720p, CRF 30)", P("compressed_whatsapp.mp4"), lambda d: compress_whatsapp(src, d)),
        ("2c lossless (uncompressed quality)", P("lossless.mkv"),       lambda d: lossless(src, d)),
        ("2d raw uncompressed, 3 s",     P("raw_3s.avi"),               lambda d: raw_uncompressed(src, d)),
        ("3  0-byte file",               P("empty.mp4"),                lambda d: empty_file(d)),
        ("4a corrupted: truncated",      P("corrupt_truncated.mp4"),    lambda d: corrupt_truncated(src, d)),
        ("4b corrupted: body scrambled", P("corrupt_body.mp4"),         lambda d: corrupt_body(src, d)),
        ("4c corrupted: header",         P("corrupt_header.mp4"),       lambda d: corrupt_header(src, d)),
    ]

    print(f"\nInput : {src}\n        {size_mb(src):.1f} MB, {probe(src)}\nOutput: {out}\n")
    for label, dst, fn in jobs:
        try:
            fn(dst)
            print(f"  [ok]   {label:<36} {os.path.basename(dst):<40} {size_mb(dst):8.2f} MB  {probe(dst) if os.path.getsize(dst) else 'empty'}")
        except Exception as e:
            print(f"  [fail] {label:<36} {e}")
    print("\nDone. Upload these through the web app, or run each engine on them (see the testing guide).")


if __name__ == "__main__":
    main()
