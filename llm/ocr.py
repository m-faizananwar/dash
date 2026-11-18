"""On-device OCR with Apple's Vision framework (macOS).

Used as the fast fallback for screenshot questions: when the vision model is
rate-limited or unavailable, read the text locally (no upload, ~0.3s) and send
it to the text model, which has its own token budget.
"""
from typing import Optional


def read_text(image_path: str) -> Optional[str]:
    try:
        import Quartz
        import Vision
        from Foundation import NSURL
    except Exception as e:  # not macOS, or pyobjc-framework-Vision missing
        print(f"[OCR] Unavailable ({e})")
        return None
    url = NSURL.fileURLWithPath_(image_path)
    src = Quartz.CGImageSourceCreateWithURL(url, None)
    if src is None:
        return None
    cg = Quartz.CGImageSourceCreateImageAtIndex(src, 0, None)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    # "Accurate" fails on this macOS build (e5rt error after ~17s), and "Fast"
    # reads a full screen in ~0.2s, which is what a live answer needs.
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelFast)
    req.setUsesLanguageCorrection_(True)
    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg, None)
    ok, err = handler.performRequests_error_([req], None)
    if not ok:
        print(f"[OCR] Failed: {err}")
        return None
    lines = []
    for obs in req.results() or []:
        cands = obs.topCandidates_(1)
        if cands:
            lines.append(str(cands[0].string()))
    text = "\n".join(lines).strip()
    return text or None
