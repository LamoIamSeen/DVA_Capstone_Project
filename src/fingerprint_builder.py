# -*- coding: UTF-8 -*-
"""
Fingerprint Builder — Build a camera fingerprint
==========================================
Builds a PRNU fingerprint for a camera from its reference videos, with:
- Input validation
- Safe fingerprint saving and loading
- Saved file integrity verification (checksum)
- Operation logging
"""

import hashlib
import json
import logging
import os
from multiprocessing import cpu_count
from pathlib import Path

import numpy as np

import prnu
from src.video_processor import VideoProcessor, VideoProcessorError

# ─── Logger setup ────────────────────────────────────────────────────────────
logger = logging.getLogger("FingerprintBuilder")

# ─── Constants ────────────────────────────────────────────────────────────────
MIN_FRAMES_REQUIRED = 10      # Minimum frames required for a reliable fingerprint
DEFAULT_FRAME_SIZE  = (1080, 1920)
FINGERPRINT_EXT     = ".npy"
METADATA_EXT        = ".json"


class FingerprintError(Exception):
    """Raised when fingerprint construction fails."""
    pass


class FingerprintBuilder:
    """
    Builds a PRNU camera fingerprint from reference videos.

    Parameters:
    ----------
    frames_dir  : Temporary directory for extracted frames
    frame_size  : Required frame size (height, width)
    """

    def __init__(
        self,
        frames_dir: str = "data/frames/reference",
        frame_size: tuple = None,
    ):
        self.frame_size = frame_size
        self.processor  = VideoProcessor(
            output_dir=frames_dir,
            frame_size=frame_size,
        )

    # ─── Public interface ────────────────────────────────────────────────────

    def build_from_videos(
        self,
        video_paths: list,
        camera_name: str,
        max_frames_per_video: int = 50,
        skip_frames: int = 5,
    ) -> np.ndarray:
        """
        Builds a camera fingerprint from a list of reference videos.

        Parameters:
        ----------
        video_paths          : Paths to reference videos
        camera_name          : Camera name (for logging and saving)
        max_frames_per_video : Maximum frames to use from each video
        skip_frames          : Frames to skip between saved frames

        Returns:
        --------
        A NumPy array representing the camera's PRNU fingerprint
        """
        if not video_paths:
            raise FingerprintError("At least one video must be provided.")

        if not camera_name or not camera_name.strip():
            raise FingerprintError("Camera name cannot be empty.")

        # Sanitize the camera name to prevent unsafe filename characters
        camera_name = self._sanitize_name(camera_name)
        logger.info("Building camera fingerprint: %s", camera_name)

        all_frames = []

        for video_path in video_paths:
            try:
                frames = self.processor.extract_frames(
                    video_path=video_path,
                    max_frames=max_frames_per_video,
                    skip_frames=skip_frames,
                )
                all_frames.extend(frames)
                logger.info(
                    "Processed %s — frames added: %d | total: %d",
                    Path(video_path).name, len(frames), len(all_frames),
                )
            except (VideoProcessorError, FileNotFoundError) as e:
                logger.warning("Skipping video due to an error: %s", e)

        if len(all_frames) < MIN_FRAMES_REQUIRED:
            raise FingerprintError(
                f"The number of valid frames ({len(all_frames)}) is below the "
                f"minimum required ({MIN_FRAMES_REQUIRED}). "
                "Add more videos or reduce skip_frames."
            )

        logger.info(
            "Extracting PRNU fingerprint from %d frames using %d processes...",
            len(all_frames), min(2, cpu_count()),
        )

        expected_shape = all_frames[0].shape
        if any(frame.shape != expected_shape for frame in all_frames):
            raise FingerprintError(
                "Reference videos have different frame resolutions. "
                "Use videos with matching native dimensions to build one fingerprint."
            )

        fingerprint = prnu.extract_multiple_aligned(
            all_frames,
            processes=min(2, cpu_count()),
            batch_size=1,
        )

        logger.info(
            "✅ Fingerprint built for camera '%s' — array shape: %s",
            camera_name, fingerprint.shape,
        )
        return fingerprint

    def save(self, fingerprint: np.ndarray, camera_name: str, save_dir: str) -> str:
        """
        Saves the fingerprint with metadata containing a checksum for later verification.

        Returns the full path to the saved fingerprint file.
        """
        camera_name = self._sanitize_name(camera_name)
        save_path   = Path(save_dir).resolve()
        save_path.mkdir(parents=True, exist_ok=True)

        fp_file   = save_path / f"{camera_name}{FINGERPRINT_EXT}"
        meta_file = save_path / f"{camera_name}{METADATA_EXT}"

        # Save the fingerprint
        np.save(str(fp_file), fingerprint)

        # Calculate a checksum to verify file integrity
        checksum = self._compute_checksum(str(fp_file))

        metadata = {
            "camera_name"    : camera_name,
            "fingerprint_shape": list(fingerprint.shape),
            "fingerprint_dtype": str(fingerprint.dtype),
            "checksum_sha256": checksum,
        }

        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        logger.info("💾 Fingerprint saved: %s", fp_file)
        return str(fp_file)

    def load(self, camera_name: str, save_dir: str) -> np.ndarray:
        """
        Loads a saved fingerprint and verifies file integrity (checksum).

        Returns a NumPy array representing the camera fingerprint.
        """
        camera_name = self._sanitize_name(camera_name)
        save_path   = Path(save_dir).resolve()

        fp_file   = save_path / f"{camera_name}{FINGERPRINT_EXT}"
        meta_file = save_path / f"{camera_name}{METADATA_EXT}"

        if not fp_file.exists():
            raise FileNotFoundError(f"Fingerprint file not found: {fp_file}")
        if not meta_file.exists():
            raise FileNotFoundError(f"Metadata file not found: {meta_file}")

        # Verify the checksum before loading
        with open(meta_file, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        stored_checksum  = metadata.get("checksum_sha256", "")
        current_checksum = self._compute_checksum(str(fp_file))

        if stored_checksum != current_checksum:
            raise FingerprintError(
                "⚠️ Security warning: fingerprint file is corrupted or modified! "
                "Rebuild the fingerprint."
            )

        fingerprint = np.load(str(fp_file))
        logger.info(
            "📂 Loaded fingerprint '%s' — shape: %s",
            camera_name, fingerprint.shape,
        )
        return fingerprint

    # ─── Helper methods ──────────────────────────────────────────────────────

    @staticmethod
    def _sanitize_name(name: str) -> str:
        """
        Sanitizes a camera name for use in filenames.
        Only letters, numbers, hyphens, underscores, and periods are allowed.
        """
        import re
        sanitized = re.sub(r"[^\w\-.]", "_", name.strip())
        if not sanitized:
            raise FingerprintError("Camera name is invalid after sanitization.")
        return sanitized

    @staticmethod
    def _compute_checksum(file_path: str) -> str:
        """Calculates a SHA-256 checksum for a file."""
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()
