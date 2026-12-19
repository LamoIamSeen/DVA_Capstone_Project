"""
C2PA adapter — wraps modules/c2pa_check.py (the team's C2PA.py, unchanged).

status values:
    ai_generated       manifest declares AI / synthetic content
    authentic          trusted signature, file unchanged, no AI declared
    signed_unverified  signature intact, signer not on trust list, no AI declared
    tampered           file changed after signing
    no_manifest        no C2PA data (normal for most videos)
    error              could not read the file
"""
import logging
import time

logger = logging.getLogger("DVA.C2PA")

_STATUS_MAP = {
    "AI_GENERATED": ("ai_generated", 0.95),
    "SIGNED_NO_AI_MARKERS": ("authentic", 0.80),
    "VALID_UNKNOWN_SIGNER": ("signed_unverified", 0.50),
    "TAMPERED_OR_INVALID": ("tampered", 0.85),
    "NO_C2PA_MANIFEST": ("no_manifest", 0.0),
    "ERROR": ("error", 0.0),
}

_VERDICTS = {
    "ai_generated": "Manifest declares AI-generated content",
    "authentic": "Trusted signature, unchanged since signing, no AI declared",
    "signed_unverified": "Signature intact, but the signer is not on the trust list",
    "tampered": "File was modified after it was signed",
    "no_manifest": "No C2PA manifest (normal for most cameras and re-encoded files)",
    "error": "Could not read C2PA data",
}


def analyze(video_path: str, options: dict = None) -> dict:
    options = options or {}
    t0 = time.time()
    try:
        from modules.c2pa_check import check_c2pa
    except ImportError as e:
        return _out("error", 0.0, "C2PA library not installed", {}, f"pip install c2pa-python ({e})", t0)

    try:
        raw = check_c2pa(video_path)
    except Exception as e:  # never let one module kill the run
        logger.exception("C2PA check crashed")
        return _out("error", 0.0, _VERDICTS["error"], {}, str(e), t0)

    status, conf = _STATUS_MAP.get(raw.get("status"), ("error", 0.0))
    err = "; ".join(map(str, raw.get("problems") or [])) if status == "error" else None
    return _out(status, conf, _VERDICTS[status], raw, err, t0)


def _out(status, conf, verdict, details, error, t0):
    return {
        "module": "c2pa",
        "status": status,
        "confidence": conf,
        "verdict": verdict,
        "details": details,
        "error": error,
        "elapsed_s": round(time.time() - t0, 2),
    }
