import json
import os
import sys
from c2pa import Reader, C2paError

MODULE_VERSION = "v4-fixed"

# Standardized IPTC digital source types indicating synthetic / AI creation
AI_SOURCE_TYPES = [
    "trainedalgorithmicmedia",
    "compositewithtrainedalgorithmicmedia",
    "algorithmicmedia",
    "synthetic",
]

# Known AI generator engines
AI_MODEL_NAMES = [
    "chatgpt", "dall-e", "openai", "midjourney", "firefly",
    "sora", "stable diffusion", "runway", "pika", "flux",
    "kling", "luma", "hailuo", "gen-3", "grok",
]

# status -> decision shown in the pipeline / UI
STATUS_TO_DECISION = {
    "NO_C2PA_MANIFEST": "INCONCLUSIVE_CHECK_PRNU_FFT",
    "ERROR": "INCONCLUSIVE_CHECK_PRNU_FFT",
    "TAMPERED_OR_INVALID": "INCONCLUSIVE_CHECK_PRNU_FFT",
    "VALID_UNKNOWN_SIGNER": "SIGNATURE_VERIFIED",
    "SIGNED_NO_AI_MARKERS": "SIGNATURE_VERIFIED",
    "AI_GENERATED": "VERIFIED_AI",
}


def _is_credential_issue(code):
    """
    True when a failure code is about the SIGNER'S CERTIFICATE
    (untrusted, expired, invalid, revoked, chain doesn't validate, etc.)
    rather than proof the file's content was changed after signing.
    """
    code = str(code)
    return (
        code.startswith("signingCredential.")
        or ".credential." in code
        or code.endswith(".untrusted")
    )


def _analyze(path):
    """
    Reads the C2PA manifest of a media file and returns a raw result dict.
    Use check_c2pa() instead, which also sets ai_generated and decision.
    """
    result = {
        "file": os.path.basename(path),
        "status": "NO_C2PA_MANIFEST",
        "decision": None,
        "validation_state": None,
        "signature_valid": None,  # True = signature intact (trusted or not)
        "signer_trusted": None,   # True only if signer is on the trust list
        "signer": None,
        "issued": None,
        "generator": None,
        "ai_generated": None,  # None = unknown, True = AI, False = no AI declared
        "ai_model": None,
        "actions": [],
        "ingredients": [],
        "problems": [],
        "untrusted_signer": False,
        "explanation": "",
    }

    # 1. Try to open the file and find the C2PA manifest
    try:
        reader = Reader(path)
    except C2paError as e:
        msg = str(e)
        if any(term in msg for term in ["ManifestNotFound", "No manifest", "JumbfNotFound"]):
            result["explanation"] = (
                "No C2PA manifest found (normal camera, or metadata stripped). "
                "This proves nothing either way. Verify with PRNU and FFT."
            )
            return result
        result["status"] = "ERROR"
        result["problems"].append(msg)
        result["explanation"] = f"Error reading C2PA structure: {msg}"
        return result
    except Exception as e:
        result["status"] = "ERROR"
        result["problems"].append(str(e))
        result["explanation"] = f"File access error: {str(e)}"
        return result

    # 2. Extract and inspect manifest data
    with reader:
        data = json.loads(reader.json())

        state = data.get("validation_state")
        result["validation_state"] = state

        # Check for signature failures / tampering
        failures = (
            data.get("validation_results", {})
            .get("activeManifest", {})
            .get("failure", [])
            or []
        )
        codes = [s.get("code") for s in failures if isinstance(s, dict)]

        # Certificate problems (untrusted, expired, invalid, revoked, ...)
        # are not proof of tampering, so keep them out of "problems".
        result["problems"] = [c for c in codes if not _is_credential_issue(c)]
        result["untrusted_signer"] = any(_is_credential_issue(c) for c in codes)

        # Signature validity is reported separately from trust.
        result["signature_valid"] = state in ("Valid", "Trusted") and len(result["problems"]) == 0
        result["signer_trusted"] = state == "Trusted"

        # 3. Read active manifest details
        active_label = data.get("active_manifest")
        active = data.get("manifests", {}).get(active_label, {})

        # Signer & timestamp
        sig = active.get("signature_info", {})
        result["signer"] = sig.get("issuer") or sig.get("common_name")
        result["issued"] = sig.get("time")

        # Generator (claim_generator_info array or claim_generator string)
        gen = active.get("claim_generator_info") or []
        if gen and isinstance(gen, list) and len(gen) > 0:
            result["generator"] = gen[0].get("name")
        elif "claim_generator" in active:
            result["generator"] = active.get("claim_generator")

        ai_found = False

        # 4. Read action history, AI tags, and software agents
        for a in active.get("assertions", []):
            if a.get("label", "").startswith("c2pa.actions"):
                for act in a.get("data", {}).get("actions", []):
                    action_type = act.get("action")
                    if action_type:
                        result["actions"].append(action_type)

                    # Software agent (dict {"name": ...} or string)
                    agent = act.get("softwareAgent")
                    agent_name = ""
                    if isinstance(agent, dict):
                        agent_name = agent.get("name", "")
                        if agent.get("version"):
                            agent_name += f" ({agent.get('version')})"
                    elif isinstance(agent, str):
                        agent_name = agent

                    if agent_name and not result["ai_model"]:
                        if any(k in agent_name.lower() for k in AI_MODEL_NAMES):
                            result["ai_model"] = agent_name

                    # Check digitalSourceType
                    dst = str(act.get("digitalSourceType", "")).lower()
                    if any(t in dst for t in AI_SOURCE_TYPES):
                        ai_found = True
                        if agent_name and not result["ai_model"]:
                            result["ai_model"] = agent_name

        # Also check the generator name for AI indicators
        if result["generator"]:
            gen_lower = str(result["generator"]).lower()
            if any(k in gen_lower for k in AI_MODEL_NAMES):
                ai_found = True
                if not result["ai_model"]:
                    result["ai_model"] = result["generator"]

        # A named AI model found in the actions also counts as an AI marker
        if result["ai_model"]:
            ai_found = True

        # 5. Inspect ingredients (edit history / composite sources)
        for ing in active.get("ingredients", []):
            ing_title = ing.get("title", "Unknown Ingredient")
            result["ingredients"].append(ing_title)
            # Scan the ingredient's own data for AI generator names
            ing_str = json.dumps(ing).lower()
            if any(k in ing_str for k in AI_MODEL_NAMES):
                ai_found = True
                if not result["ai_model"]:
                    result["ai_model"] = f"AI source in ingredient: {ing_title}"

        # 6. Final status and human-readable explanation
        # A file only counts as tampered if there's a REAL integrity problem
        # (hash/signature mismatch), or the state is Invalid for a reason
        # OTHER than a certificate issue.
        tampered = len(result["problems"]) > 0 or (
            state == "Invalid" and not result["untrusted_signer"]
        )

        if tampered:
            result["status"] = "TAMPERED_OR_INVALID"
            result["explanation"] = (
                f"Cryptographic validation failed: {', '.join(map(str, result['problems']))}. "
                "File was modified after signing."
            )
        elif ai_found:
            result["status"] = "AI_GENERATED"
            cred_note = (
                " Note: the signer's certificate could not be fully verified, "
                "but the AI declaration in the manifest is still read."
                if result["untrusted_signer"] else ""
            )
            model_info = f" using {result['ai_model']}" if result["ai_model"] else ""
            result["explanation"] = (
                f"C2PA manifest declares the content was synthetically generated{model_info} "
                f"(signed by: {result['signer']}).{cred_note}"
            )
        elif state == "Trusted":
            result["status"] = "SIGNED_NO_AI_MARKERS"
            signer_info = f"Signed by {result['signer']}" if result["signer"] else "Trusted signer"
            result["explanation"] = (
                f"Signature is valid, the signer is trusted, and the file was not modified "
                f"after signing. {signer_info}. No AI generation markers were declared. "
                "This does not by itself prove the content is real."
            )
        else:
            result["status"] = "VALID_UNKNOWN_SIGNER"
            result["explanation"] = (
                f"The signature is verified and the file was not modified after signing "
                f"(signer: {result['signer']}). The signer is not on the trust list, so "
                "who signed it is not confirmed. No AI markers were declared. "
                "Signature verified. Continue with PRNU and FFT for the video itself."
            )

    return result


def _finalize(result):
    """Sets ai_generated (None/True/False) and decision from status."""
    status = result["status"]
    if status == "AI_GENERATED":
        result["ai_generated"] = True
    elif status == "SIGNED_NO_AI_MARKERS":
        result["ai_generated"] = False
    else:
        result["ai_generated"] = None  # C2PA cannot tell

    result["decision"] = STATUS_TO_DECISION.get(status, "INCONCLUSIVE_CHECK_PRNU_FFT")
    return result


def check_c2pa(path):
    """
    Analyzes a media file (video or image) for C2PA provenance.
    Returns a dict. Use result["decision"] as the main output:
      INCONCLUSIVE_CHECK_PRNU_FFT, SIGNATURE_VERIFIED, VERIFIED_AI
    ai_generated is True only for AI_GENERATED, False only for SIGNED_NO_AI_MARKERS,
    and None otherwise.
    """
    return _finalize(_analyze(path))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        target = sys.argv[1]
    else:
        target = input("Enter the image or video file path to test: ").strip().strip('"')

    if target:
        if os.path.exists(target):
            print(json.dumps(check_c2pa(target), indent=2))
        else:
            print(f"Error: File '{target}' does not exist.")
    else:
        print("No file provided.")