"""
dva — Digital Video Authentication orchestration layer.

Each adapter wraps one team's original code and returns the shared DVA contract:
    {
        "module":     "c2pa" | "fft" | "prnu",
        "status":     str,            # module-specific, see each adapter
        "confidence": float 0..1,
        "verdict":    str,            # human-readable one-liner
        "details":    dict,
        "error":      str | None,
    }
"""
