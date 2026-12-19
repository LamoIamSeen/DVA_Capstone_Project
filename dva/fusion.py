"""
fusion.py — combine the three module results into one verdict.

The modules are not equally strong, so this is a rule ladder, not an average:

  C2PA AI declaration   strong   a signed statement from the generator
  PRNU camera match     strong   sensor noise of a known, real camera
  C2PA tampered         strong   file changed after signing
  PRNU AI-set match     moderate matches a fingerprint built from AI videos
  C2PA trusted, no AI   moderate proves who signed it, not that the content is real
  FFT slope             weak     ~65% on unseen generators; tie-breaker only

PRNU "no match" is NOT evidence of AI: it only means the video did not come from
one of the reference cameras in the library.
"""

LABELS = {
    "AI_GENERATED": ("AI-generated", "ai"),
    "AUTHENTIC": ("Authentic camera footage", "real"),
    "TAMPERED": ("Modified after signing", "tamper"),
    "LIKELY_AI": ("Likely AI-generated", "ai"),
    "SIGNED_NO_AI": ("Signed provenance, no AI declared", "real"),
    "LEANS_AI": ("Inconclusive: weak AI indication", "lean-ai"),
    "LEANS_REAL": ("Inconclusive: weak real indication", "lean-real"),
    "INCONCLUSIVE": ("Inconclusive", "neutral"),
}


def _evidence(c2pa, fft, prnu):
    ev = []
    cs = c2pa.get("status")
    cd = c2pa.get("details") or {}
    if cs == "ai_generated":
        model = f" ({cd.get('ai_model')})" if cd.get("ai_model") else ""
        ev.append(("C2PA", "ai", "strong", f"Manifest declares synthetic content{model}"))
    elif cs == "tampered":
        ev.append(("C2PA", "tamper", "strong", "Signature or hash check failed: changed after signing"))
    elif cs == "authentic":
        ev.append(("C2PA", "real", "moderate", f"Trusted signature by {cd.get('signer') or 'a trusted signer'}, no AI declared"))
    elif cs == "signed_unverified":
        ev.append(("C2PA", "real", "weak", f"Valid signature by an untrusted signer ({cd.get('signer') or 'unknown'})"))
    elif cs == "no_manifest":
        ev.append(("C2PA", "neutral", "none", "No manifest. Proves nothing either way"))
    else:
        ev.append(("C2PA", "neutral", "none", c2pa.get("verdict") or "Not available"))

    ps = prnu.get("status")
    pd = prnu.get("details") or {}
    if ps == "authentic":
        ev.append(("PRNU", "real", "strong",
                   f"Matches '{pd.get('best_match')}' (avg PCE {pd.get('best_score', 0):.1f}, gap {pd.get('score_gap', 0):.0f}%)"))
    elif ps == "ai_reference_match":
        ev.append(("PRNU", "ai", "moderate",
                   f"Matches AI reference set '{pd.get('best_match')}' (avg PCE {pd.get('best_score', 0):.1f}, gap {pd.get('score_gap', 0):.0f}%)"))
    elif ps == "ambiguous":
        ev.append(("PRNU", "neutral", "weak", prnu.get("verdict")))
    elif ps == "no_match":
        ev.append(("PRNU", "neutral", "none",
                   f"No reference camera matched (best avg PCE {pd.get('best_score', 0):.1f} vs threshold {pd.get('pce_threshold', 0):.0f})"))
    else:
        ev.append(("PRNU", "neutral", "none", prnu.get("verdict") or "Not available"))

    fs = fft.get("status")
    if fs == "ai_generated":
        ev.append(("FFT", "ai", "weak", fft.get("verdict")))
    elif fs == "authentic":
        ev.append(("FFT", "real", "weak", fft.get("verdict")))
    else:
        ev.append(("FFT", "neutral", "none", fft.get("verdict") or "Not available"))

    return [{"module": m, "direction": d, "strength": s, "finding": f} for m, d, s, f in ev]


def combine(c2pa: dict, fft: dict, prnu: dict) -> dict:
    cs, fs, ps = c2pa.get("status"), fft.get("status"), prnu.get("status")
    pd = prnu.get("details") or {}
    notes = []

    if cs == "ai_generated":
        code, basis = "AI_GENERATED", "The file's own C2PA manifest declares it as AI-generated or AI-composited."
        if ps == "authentic":
            notes.append("PRNU also matched a real camera, so this may be real footage edited or composited with AI.")
    elif ps == "authentic":
        code, basis = "AUTHENTIC", (f"Its sensor noise matches the reference camera '{pd.get('best_match')}', "
                                    "which a generated video cannot reproduce.")
        if cs == "tampered":
            notes.append("C2PA reports the file was changed after signing: the source camera is real, but the content may be edited.")
        if fs == "ai_generated":
            notes.append("FFT leaned AI, but it is a weak signal and is outweighed by the PRNU match.")
    elif cs == "tampered":
        code, basis = "TAMPERED", "The C2PA signature no longer matches the file: it was modified after signing."
    elif ps == "ai_reference_match":
        code, basis = "LIKELY_AI", (f"Its noise pattern matches '{pd.get('best_match')}', a fingerprint built from "
                                    "AI-generated videos, and no real reference camera.")
        notes.append("This relies on the AI videos in your reference set sharing a common noise pattern "
                     "(e.g. same generator / upscaler); it is weaker evidence than a real-camera match.")
        if fs == "authentic":
            notes.append("FFT leaned real (weak signal).")
        if cs == "authentic":
            notes.append("A trusted C2PA signer declared no AI. Worth a manual review.")
    elif cs == "authentic":
        code, basis = "SIGNED_NO_AI", ("A trusted signer vouches for this file and declared no AI. "
                                       "This proves origin, not that the content is real.")
        if fs == "ai_generated":
            notes.append("FFT leaned AI (weak signal). Worth a manual review.")
    elif fs == "ai_generated":
        code, basis = "LEANS_AI", ("No strong evidence either way. Only the FFT check leans AI, "
                                   "and it is right about 65% of the time.")
    elif fs == "authentic":
        code, basis = "LEANS_REAL", ("No strong evidence either way. Only the FFT check leans real, "
                                     "and it is right about 65% of the time.")
    else:
        code, basis = "INCONCLUSIVE", "None of the three checks produced usable evidence for this clip."

    if ps == "no_match" and code in ("LEANS_AI", "LEANS_REAL", "INCONCLUSIVE"):
        notes.append("PRNU found no match. That only means the video is not from a camera in your reference library; "
                     "it is not evidence of AI.")
    if ps == "unavailable":
        notes.append("PRNU did not run: no camera fingerprints have been built yet.")
    if cs == "signed_unverified":
        notes.append("C2PA signature is intact but the signer is not on the trust list.")

    title, tone = LABELS[code]
    return {"code": code, "title": title, "tone": tone, "basis": basis,
            "notes": notes, "evidence": _evidence(c2pa, fft, prnu)}
