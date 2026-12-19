# -*- coding: UTF-8 -*-
"""
config.py — EDIT THE PATHS HERE.

Use full Windows paths with an r in front, e.g. r"C:\\Users\\me\\PRNU\\data\\fingerprints".
Relative paths are relative to this folder (the DVA_WebApp folder).
Leave a value as "" to use the default shown in the comment.
"""

# ── ffmpeg (needed by the FFT check) ─────────────────────────────────────────
# Full path to ffmpeg.exe, or the folder that contains it.
# ""  -> use ffmpeg from PATH, or search the usual install folders.
FFMPEG_PATH = r""
# example: FFMPEG_PATH = r"C:\ffmpeg\bin\ffmpeg.exe"

# ── PRNU ─────────────────────────────────────────────────────────────────────
# Folder with your built fingerprints (CameraName.npy + CameraName.json).
# Point this at your existing PRNU project to reuse fingerprints made by main.py.
FINGERPRINTS_DIR = r"data\fingerprints"
# example: FINGERPRINTS_DIR = r"C:\Users\me\Desktop\PRNU\data\fingerprints"

# Folder with one sub-folder of reference videos per camera.
REFERENCE_VIDEOS_DIR = r"data\reference_videos"
# example: REFERENCE_VIDEOS_DIR = r"C:\Users\me\Desktop\PRNU\data\reference_videos"

PCE_THRESHOLD = 45.0          # same as main.py

# Fingerprints built from AI-generated videos (not a real camera). A match to one
# of these is reported as "Likely AI-generated", never as "Authentic camera footage".
# "auto" = any fingerprint whose name has "AI" as a separate word (AI-Videos_v, AI_Videos_h).
AI_REFERENCE_CAMERAS = "auto"
# or list them yourself: AI_REFERENCE_CAMERAS = ["AI-Videos_v", "AI_Videos_h"]

# Fingerprints to skip. Two fingerprints of the SAME camera make every video from it
# "Ambiguous" (score gap < 15%), so keep only one per camera.
# Iphone14_Pro_Max is an older duplicate of Iphone_14_Pro_Max (which has reference videos).
IGNORE_FINGERPRINTS = ["Iphone14_Pro_Max"]

# ── Working folders (normally no need to change) ─────────────────────────────
UPLOAD_DIR = r"uploads"       # uploaded videos while they are analyzed
WORK_DIR = r"work"            # temporary extracted frames (deleted after each job)
RESULTS_DIR = r"results\web"  # report.json + PRNU charts per analysis
KEEP_UPLOADS = False          # True keeps each uploaded video after analysis
MAX_UPLOAD_MB = 500

# ─── Upload security ─────────────────────────────────────────────────────────
MAX_QUEUE = 10                # most videos waiting in the queue at once (more -> "server busy")
UPLOADS_PER_10_MIN = 20       # uploads allowed per client IP address in 10 minutes
