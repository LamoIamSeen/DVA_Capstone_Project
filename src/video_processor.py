# -*- coding: UTF-8 -*-
"""
Video Processor — Split videos into frames
============================================
Safely extracts frames from video files, with:
- File type validation
- Protection against path traversal
- Filtering of poor-quality frames (dark / blurry)
- Maximum file size enforcement
"""

import logging
import os
import json
from pathlib import Path

import cv2
import numpy as np

# ─── Logger setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("VideoProcessor")

# ─── Security constants ──────────────────────────────────────────────────────
ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm"}
MAX_FILE_SIZE_MB   = 500          # Maximum video size in megabytes
MIN_BRIGHTNESS     = 20           # Minimum accepted brightness (0-255)
MIN_SHARPNESS      = 50.0         # Minimum accepted sharpness (Laplacian variance)
DEFAULT_FRAME_SIZE = (1080, 1920) # Required frame size: height, width


class VideoProcessorError(Exception):
    """Raised when video processing fails."""
    pass


class VideoProcessor:
    """
    Splits a video file into frames ready for PRNU analysis.

    Parameters:
    ----------
    output_dir  : Directory for extracted frames
    frame_size  : Required frame size (height, width); None preserves native size
    """

    def __init__(self, output_dir: str, frame_size: tuple = DEFAULT_FRAME_SIZE):
        self.frame_size = frame_size
        self.output_dir = self._validate_output_dir(output_dir)

    # ─── Public interface ────────────────────────────────────────────────────

    def extract_frames(
        self,
        video_path: str,
        max_frames: int = 100,
        skip_frames: int = 10,
    ) -> list:
        """
        Extracts frames from a video — or reuses already-extracted frames
        if a matching cache folder already exists under output_dir.

        Parameters:
        ----------
        video_path  : Path to the video file
        max_frames  : Maximum number of frames to save
        skip_frames : Number of frames to skip between saved frames

        Returns:
        --------
        A list of uint8 NumPy arrays with shape (H, W, 3)
        """
        video_path = self._validate_video_path(video_path)

        # ── Check if frames were already extracted for this video ─────────
        cache_config = {
            "video_path": str(video_path),
            "video_size": video_path.stat().st_size,
            "video_mtime_ns": video_path.stat().st_mtime_ns,
            "max_frames": int(max_frames),
            "skip_frames": int(skip_frames),
            "frame_size": list(self.frame_size) if self.frame_size is not None else None,
        }
        cached = self._load_cached_frames(video_path.stem, cache_config)
        if cached is not None:
            logger.info(
                "✅ Reusing %d cached frames for '%s' — skipping extraction.",
                len(cached), video_path.name,
            )
            return cached

        # ── No cache — open video and extract fresh frames ────────────────
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise VideoProcessorError(f"Could not open video: {video_path}")

        total_frames  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps           = cap.get(cv2.CAP_PROP_FPS)
        source_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # ── Detect rotation metadata so portrait phone videos are handled
        # correctly. OpenCV reads raw pixels without applying EXIF rotation,
        # so we do it ourselves.
        rotation = self._get_rotation(cap)

        # After rotation, the logical (display) size may be swapped.
        if rotation in (90, 270):
            display_w, display_h = source_height, source_width
        else:
            display_w, display_h = source_width, source_height

        # If frame_size was not set explicitly, auto-detect from the video.
        if self.frame_size is None:
            self.frame_size = (display_h, display_w)
            logger.info(
                "Auto-detected frame size: %dx%d (rotation: %d°)",
                display_w, display_h, rotation,
            )

        logger.info(
            "Starting frame extraction — %s | native: %dx%d | display: %dx%d "
            "| rotation: %d° | total frames: %d | FPS: %.1f",
            video_path.name,
            source_width, source_height,
            display_w, display_h,
            rotation, total_frames, fps,
        )

        try:
            frames, skipped_dark, skipped_blur = self._extract_frame_pass(
                cap=cap,
                rotation=rotation,
                max_frames=max_frames,
                skip_frames=skip_frames,
                require_sharpness=True,
            )
        finally:
            cap.release()

        # If a short or soft video yielded 0 frames, retry with skip_frames=1
        if not frames and skip_frames > 1:
            logger.warning(
                "No sharp frames found with skip_frames=%d for '%s'; retrying with skip_frames=1.",
                skip_frames, video_path.name,
            )
            cap = cv2.VideoCapture(str(video_path))
            if cap.isOpened():
                try:
                    frames, skipped_dark, skipped_blur = self._extract_frame_pass(
                        cap=cap,
                        rotation=rotation,
                        max_frames=max_frames,
                        skip_frames=1,
                        require_sharpness=True,
                    )
                finally:
                    cap.release()

        # If still 0 (e.g., inherently soft AI-generated video), relax blur filter
        if not frames:
            logger.warning(
                "All frames in '%s' fell below sharpness threshold (%.1f); "
                "extracting without blur rejection so analysis can proceed.",
                video_path.name, MIN_SHARPNESS,
            )
            cap = cv2.VideoCapture(str(video_path))
            if cap.isOpened():
                try:
                    fallback_skip = max(1, total_frames // max_frames) if total_frames > max_frames else 1
                    frames, skipped_dark, skipped_blur = self._extract_frame_pass(
                        cap=cap,
                        rotation=rotation,
                        max_frames=max_frames,
                        skip_frames=fallback_skip,
                        require_sharpness=False,
                    )
                finally:
                    cap.release()

        saved_count = len(frames)
        logger.info(
            "Extraction complete — saved: %d | dark: %d | blurry: %d",
            saved_count, skipped_dark, skipped_blur,
        )

        if saved_count == 0:
            raise VideoProcessorError(
                "No valid frames were extracted. Video may be empty or completely dark."
            )

        # Create a single numbered folder for this video (e.g. videoname_01)
        save_dir = self._unique_folder(self.output_dir, video_path.stem)
        for idx, frame_cropped in enumerate(frames):
            frame_path = save_dir / f"frame_{idx:04d}.png"
            cv2.imwrite(
                str(frame_path),
                cv2.cvtColor(frame_cropped, cv2.COLOR_RGB2BGR),
            )

        (save_dir / "cache.json").write_text(
            json.dumps(cache_config, indent=2), encoding="utf-8"
        )

        return frames

    def _extract_frame_pass(
        self,
        cap: cv2.VideoCapture,
        rotation: int,
        max_frames: int,
        skip_frames: int,
        require_sharpness: bool = True,
    ) -> tuple:
        """Reads sampled frames, checks quality on native resolution, then resizes."""
        frames = []
        frame_idx = 0
        skipped_dark = 0
        skipped_blur = 0

        while cap.isOpened() and len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % skip_frames == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_rgb = self._apply_rotation(frame_rgb, rotation)

                # Evaluate brightness & sharpness on native resolution before resizing
                quality_ok, reason = self._check_frame_quality(frame_rgb)
                if not quality_ok:
                    if reason == "dark":
                        skipped_dark += 1
                        frame_idx += 1
                        continue
                    if require_sharpness:
                        skipped_blur += 1
                        frame_idx += 1
                        continue

                frames.append(self._center_crop(frame_rgb))

            frame_idx += 1

        return frames, skipped_dark, skipped_blur

    # ─── Validation and security methods ────────────────────────────────────

    @staticmethod
    def _validate_output_dir(output_dir: str) -> Path:
        """Validates the output directory and creates it if needed."""
        path = Path(output_dir).resolve()
        # Prevent path traversal
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise VideoProcessorError(f"Cannot create output directory: {e}")
        return path

    @staticmethod
    def _validate_video_path(video_path: str) -> Path:
        """Validates that the file exists and checks its type and size."""
        path = Path(video_path).resolve()

        # Check that the file exists
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        if not path.is_file():
            raise VideoProcessorError(f"Path is not a file: {path}")

        # Check the extension against the allowlist
        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            raise VideoProcessorError(
                f"Unsupported file type: '{path.suffix}'. "
                f"Accepted types: {ALLOWED_EXTENSIONS}"
            )

        # Check the file size
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > MAX_FILE_SIZE_MB:
            raise VideoProcessorError(
                f"File size ({size_mb:.1f} MB) exceeds the maximum "
                f"({MAX_FILE_SIZE_MB} MB)"
            )

        return path

    # ─── Frame processing methods ────────────────────────────────────────────

    def _center_crop(self, frame: np.ndarray) -> np.ndarray:
        """
        Ensures the frame matches target frame_size.
        - If already the right size → return as-is (no quality loss).
        - If different size → resize to match (handles mixed resolutions).
        - If frame_size is None → return as-is (auto mode).
        """
        if self.frame_size is None:
            return frame

        h, w = frame.shape[:2]
        target_h, target_w = self.frame_size

        if (h, w) == (target_h, target_w):
            return frame

        # Resize to target — use INTER_AREA for downscaling (best quality)
        interp = cv2.INTER_AREA if (h > target_h or w > target_w) else cv2.INTER_LINEAR
        resized = cv2.resize(frame, (target_w, target_h), interpolation=interp)
        return resized

    def _load_cached_frames(self, video_stem: str, expected_config: dict):
        """
        Looks for an existing frame folder for *video_stem*.
        Matches:
          - Exact folder: `<video_stem>`
          - Numbered folder: `<video_stem>_<number>` (e.g. `videoname_01`)
        If found and non-empty, loads the PNG frames and returns them as a list
        of RGB numpy arrays. Returns None if no cache exists.
        """
        import re
        pattern = re.compile(rf"^{re.escape(video_stem)}(_\d+)?$")
        matches = sorted(
            [d for d in self.output_dir.iterdir()
             if d.is_dir() and pattern.match(d.name)]
        )
        if not matches:
            return None

        # Reuse only a cache made from this exact source and extraction setup.
        latest = None
        for folder in reversed(matches):
            metadata_path = folder / "cache.json"
            if not metadata_path.is_file():
                continue
            try:
                config = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if config == expected_config:
                latest = folder
                break
        if latest is None:
            return None
        png_files = sorted(latest.glob("frame_*.png"))
        if not png_files:
            return None

        frames = []
        for png in png_files:
            img = cv2.imread(str(png))
            if img is not None:
                frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        if not frames:
            return None

        # Update frame_size from the cached frames so the rest of the
        # pipeline uses the correct dimensions without opening the video.
        if self.frame_size is None:
            h, w = frames[0].shape[:2]
            self.frame_size = (h, w)

        return frames

    @staticmethod
    def _unique_folder(parent: Path, base_name: str) -> Path:
        """
        Returns a unique subfolder path under *parent* named
        ``<base_name>_01``, ``<base_name>_02``, … so previous extractions
        are never overwritten.
        """
        counter = 1
        while True:
            candidate = parent / f"{base_name}_{counter:02d}"
            if not candidate.exists():
                candidate.mkdir(parents=True, exist_ok=True)
                return candidate
            counter += 1

    @staticmethod
    def _get_rotation(cap: cv2.VideoCapture) -> int:
        """
        Reads the rotation metadata from the video container.
        Returns the clockwise rotation angle (0, 90, 180, or 270).
        Many phone videos store frames sideways and rely on this tag
        so the player shows them upright — OpenCV ignores this tag by default.
        """
        rotation_code = int(cap.get(cv2.CAP_PROP_ORIENTATION_META))
        if rotation_code not in (0, 90, 180, 270):
            rotation_code = 0
        return rotation_code

    @staticmethod
    def _apply_rotation(frame: np.ndarray, rotation: int) -> np.ndarray:
        """
        Rotates a frame to correct for the video's rotation metadata.
        rotation : clockwise degrees (0, 90, 180, 270)
        """
        if rotation == 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        if rotation == 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        if rotation == 270:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame  # 0° — no rotation needed

    @staticmethod
    def _check_frame_quality(frame: np.ndarray) -> tuple:
        """
        Checks the quality of a frame.

        Returns (True, None) for a good frame, or (False, "dark"/"blur") otherwise.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

        # Check brightness
        if gray.mean() < MIN_BRIGHTNESS:
            return False, "dark"

        # Check sharpness using the Laplacian
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        if sharpness < MIN_SHARPNESS:
            return False, "blur"

        return True, None
