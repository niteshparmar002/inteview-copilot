"""faster-whisper worker.

One background thread owns the model (CTranslate2 isn't happy being driven
from many threads at once). Jobs are prioritised: finals before partials,
interviewer (system) before the user (mic). Stale partials are dropped so
captions never lag behind reality.

The job queue is bounded (`MAX_QUEUE`). When it's full, the least important
job is evicted: partials before finals, the user's speech before the
interviewer's, oldest first among equals. A new job less important than
everything queued is dropped instead. Dropped jobs are reported through their
`on_drop` callback, so nothing disappears silently.
"""

from __future__ import annotations

import heapq
import itertools
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import resources

log = logging.getLogger(__name__)

DOWNLOAD_MB = {"tiny": 75, "base": 145, "small": 485, "medium": 1_500, "large-v3": 3_100}


class ResourceError(RuntimeError):
    pass


class ModelLoadError(RuntimeError):
    """Raised to jobs when the model can't be loaded; the message is user-facing."""


def _not_cached(e: BaseException) -> bool:
    chain = [e, *(x for x in (e.__cause__, e.__context__) if x)]
    return any(type(x).__name__ == "LocalEntryNotFoundError" for x in chain)


def _offline(e: BaseException) -> bool:
    text = f"{type(e).__name__} {e}".lower()
    return _not_cached(e) or any(k in text for k in ("connection", "connect", "resolve", "network", "offline", "timed out"))


def friendly_load_error(e: BaseException, model: str, device: str) -> str:
    if isinstance(e, ResourceError):
        return str(e)
    msg = str(e)
    if device == "cuda" and "cuda" in msg.lower():
        return f"GPU (CUDA) unavailable: {msg}. Choose CPU in Audio Settings → Speech recognition."
    if _offline(e):
        return (f"The '{model}' speech model hasn't been downloaded yet, and there's no internet connection. "
                f"Connect once to download it (about {DOWNLOAD_MB.get(model, 0)} MB); after that, transcription works offline.")
    if isinstance(e, MemoryError):
        return f"Ran out of memory loading the '{model}' speech model. Choose a smaller model in Audio Settings → Speech recognition."
    return msg


def load_whisper(model: str, device: str, compute_type: str, root: Path, factory: Callable[..., Any] | None = None) -> Any:
    """Load from the local cache first, so a downloaded model never needs the network.
    Only a model that isn't cached triggers a download."""
    if factory is None:
        from faster_whisper import WhisperModel as factory  # noqa: N813
    root.mkdir(parents=True, exist_ok=True)
    try:
        return factory(model, device=device, compute_type=compute_type, download_root=str(root), local_files_only=True)
    except Exception as e:
        if not _not_cached(e):
            raise  # a real load failure (corrupt files, CUDA, memory): don't mask it with a download
    log.info("downloading speech model %s (~%s MB)", model, DOWNLOAD_MB.get(model, "?"))
    return factory(model, device=device, compute_type=compute_type, download_root=str(root))

# Phrases Whisper is known to hallucinate on silence / noise.
HALLUCINATIONS = {
    "thank you.", "thanks for watching!", "thank you for watching.", "thanks for watching.", "you", "bye.",
    "subtitles by the amara.org community", "please subscribe.", ".", "...",
}


@dataclass
class Transcript:
    text: str
    language: str | None
    language_probability: float | None
    duration_s: float
    elapsed_s: float


@dataclass(order=True)
class _Job:
    priority: int
    seq: int
    audio: np.ndarray = field(compare=False)
    language: str | None = field(compare=False)
    on_done: Callable[[Transcript | None, Exception | None], None] = field(compare=False)
    stale: Callable[[], bool] = field(compare=False, default=lambda: False)
    on_drop: Callable[[], None] = field(compare=False, default=lambda: None)


MAX_QUEUE = 32


class JobQueue:
    """Thread-safe bounded priority queue with an eviction policy (see module doc)."""

    def __init__(self, maxsize: int = MAX_QUEUE):
        self.maxsize = maxsize
        self._heap: list[_Job] = []
        self._cv = threading.Condition()
        self.dropped = 0

    def qsize(self) -> int:
        with self._cv:
            return len(self._heap)

    def put(self, job: _Job) -> None:
        victim: _Job | None = None
        with self._cv:
            if job.priority >= 0 and len(self._heap) >= self.maxsize:
                # Least important = highest priority number; among equals, the oldest.
                worst = max((j for j in self._heap if j.priority >= 0), key=lambda j: (j.priority, -j.seq), default=None)
                if worst is None or job.priority > worst.priority:
                    victim = job
                else:
                    self._heap.remove(worst)
                    heapq.heapify(self._heap)
                    victim = worst
                self.dropped += 1
            if victim is not job:
                heapq.heappush(self._heap, job)
                self._cv.notify()
        if victim is not None:
            victim.on_drop()

    def get(self) -> _Job:
        with self._cv:
            while not self._heap:
                self._cv.wait()
            return heapq.heappop(self._heap)


class WhisperEngine:
    def __init__(self, models_dir: Path, on_status: Callable[[dict], None] | None = None, loader: Callable[..., Any] | None = None):
        self.models_dir = models_dir
        self.on_status = on_status or (lambda s: None)
        self._loader = loader
        self._model: Any = None
        self._config: tuple[str, str, str] | None = None
        self._q = JobQueue()
        self._seq = itertools.count()
        self._lock = threading.Lock()
        self.state = "idle"  # idle | loading | ready | error
        self.error: str | None = None
        self.warning: str | None = None  # e.g. the model only just fits in memory
        self.device: str | None = None
        self.compute_type: str | None = None
        self._desired: tuple[str, str, str] = ("small", "auto", "auto")
        threading.Thread(target=self._run, name="whisper", daemon=True).start()

    def configure(self, model: str, device: str = "auto", compute_type: str = "auto") -> None:
        """Set the desired model; it is (re)loaded lazily by the worker."""
        self._desired = (model, device, compute_type)

    def status(self) -> dict:
        return {
            "state": self.state,
            "model": self._config[0] if self._config else None,
            "device": self.device,
            "computeType": self.compute_type,
            "error": self.error,
            "queue": self._q.qsize(),
            "dropped": self._q.dropped,
            "warning": self.warning,
        }

    def _set(self, state: str, error: str | None = None) -> None:
        self.state, self.error = state, error
        self.on_status(self.status())

    @staticmethod
    def resolve_device(device: str, compute_type: str) -> tuple[str, str]:
        if device == "auto":
            try:
                import ctranslate2

                device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
            except Exception:
                device = "cpu"
        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"
        return device, compute_type

    def ensure_loaded(self, model: str, device: str = "auto", compute_type: str = "auto") -> None:
        """Load (or switch) the model. Blocking — call from a worker thread."""
        device, compute_type = self.resolve_device(device, compute_type)
        cfg = (model, device, compute_type)
        with self._lock:
            if self._model is not None and self._config == cfg:
                return
            self._config = cfg
            self.device, self.compute_type = device, compute_type
            self._set("loading")
            try:
                mem = resources.memory()
                if device == "cpu" and resources.fit(model, mem) == "too_big":
                    suggest = resources.largest_fitting(mem)
                    raise ResourceError(
                        f"Not enough memory for the '{model}' speech model (needs about "
                        f"{resources.MODEL_RAM_MB[model] / 1024:.1f} GB; this computer allows "
                        f"{(mem.total_mb or 0) / 1024:.1f} GB). "
                        + (f"Choose '{suggest}' in Audio Settings → Speech recognition." if suggest else
                           "There isn't enough memory for any speech model; type your questions instead.")
                    )
                self.warning = (
                    f"The '{model}' model needs about {resources.MODEL_RAM_MB.get(model, 0) / 1024:.1f} GB but only "
                    f"{(mem.available_mb or 0) / 1024:.1f} GB is free. Transcription may be slow; close other apps "
                    "or choose a smaller model."
                    if device == "cpu" and resources.fit(model, mem) == "tight" else None
                )
                if self._loader:
                    self._model = self._loader(model, device=device, compute_type=compute_type)
                else:
                    self._model = load_whisper(model, device, compute_type, self.models_dir)
                self._set("ready")
            except Exception as e:
                self._model = None
                log.error("whisper model load failed: %s", e)
                msg = friendly_load_error(e, model, device)
                self._set("error", msg)
                raise ModelLoadError(msg) from e

    def submit(
        self,
        audio: np.ndarray,
        *,
        final: bool,
        interviewer: bool,
        language: str | None,
        on_done: Callable[[Transcript | None, Exception | None], None],
        stale: Callable[[], bool] = lambda: False,
        on_drop: Callable[[], None] = lambda: None,
    ) -> None:
        priority = (0 if final else 2) + (0 if interviewer else 1)
        self._q.put(_Job(priority, next(self._seq), audio, language, on_done, stale, on_drop))

    @property
    def queue_depth(self) -> int:
        return self._q.qsize()

    def preload(self) -> None:
        """Load the configured model in the background (no-op if loaded)."""
        self._q.put(_Job(-1, next(self._seq), np.zeros(0, np.float32), None, lambda *_: None))

    def _run(self) -> None:
        while True:
            job = self._q.get()
            if job.stale():
                continue
            try:
                self.ensure_loaded(*self._desired)
                if job.priority < 0:  # preload job
                    continue
                job.on_done(self.transcribe(job.audio, job.language), None)
            except Exception as e:  # report, keep the worker alive
                job.on_done(None, e)

    def transcribe(self, audio: np.ndarray, language: str | None) -> Transcript | None:
        if self._model is None:
            raise RuntimeError("speech model not loaded")
        t0 = time.monotonic()
        segments, info = self._model.transcribe(
            audio,
            language=language,  # None → automatic language detection (multilingual)
            beam_size=1,
            vad_filter=False,  # we already segment with our own VAD
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        kept = []
        for seg in segments:
            text = seg.text.strip()
            if not text:
                continue
            if getattr(seg, "no_speech_prob", 0) > 0.6 and getattr(seg, "avg_logprob", 0) < -1.0:
                continue
            kept.append(text)
        text = " ".join(kept).strip()
        if not text or text.lower() in HALLUCINATIONS:
            return None
        return Transcript(
            text=text,
            language=getattr(info, "language", None),
            language_probability=getattr(info, "language_probability", None),
            duration_s=len(audio) / 16_000,
            elapsed_s=time.monotonic() - t0,
        )
