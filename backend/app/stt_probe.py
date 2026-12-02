"""Lightweight speech-stack availability check.

Phase 1 only verifies that faster-whisper/CTranslate2 import inside the
frozen sidecar; model loading and transcription arrive in Phase 2. Imported
lazily so backend startup stays fast.
"""

from __future__ import annotations


def probe() -> dict:
    try:
        import ctranslate2
        import faster_whisper

        return {
            "available": True,
            "fasterWhisper": faster_whisper.__version__,
            "ctranslate2": ctranslate2.__version__,
            "cudaDevices": ctranslate2.get_cuda_device_count(),
            "cpuComputeTypes": sorted(ctranslate2.get_supported_compute_types("cpu")),
        }
    except Exception as e:  # pragma: no cover - depends on platform wheels
        return {"available": False, "error": f"{type(e).__name__}: {e}"}
