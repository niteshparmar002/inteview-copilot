"""Routes audio frames → frame guard → per-source segmenters → whisper → transcript events.

Nothing here blocks: `ingest` does cheap VAD work on the event loop, whisper
runs on its own thread behind a bounded queue, and results hop back to the
loop. Capture (in the Rust shell) never waits on any of it.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import time
from collections.abc import Callable

from ..audio_frames import AudioFrame
from ..pipeline.frames import FrameGuard
from ..pipeline.status import PipelineStatus
from ..settings import SettingsRepo
from .engine import Transcript, WhisperEngine
from .segmenter import Segmenter, Utterance

log = logging.getLogger(__name__)

SPEAKER = {"mic": "you", "system": "interviewer"}
ERROR_REPEAT_S = 30.0
CAPTURE_IDLE_S = 1.5  # no frames for this long → that source is no longer capturing


class TranscriptionService:
    """Thread model: `ingest` runs on the asyncio loop (cheap VAD work);
    whisper runs on its own thread and results hop back to the loop."""

    def __init__(self, engine: WhisperEngine, settings: SettingsRepo, emit: Callable[[dict], None],
                 status: PipelineStatus | None = None):
        self.engine = engine
        self.settings = settings
        self.emit = emit
        self.status = status
        self.guard = FrameGuard()
        self._pending_finals = 0
        self._last_frame_at: dict[str, float] = {}
        self._watch_task: asyncio.Task | None = None
        self._last_error: tuple[str, float] = ("", 0.0)
        self.loop: asyncio.AbstractEventLoop | None = None
        self.enabled = False
        self.paused = False
        self.frames = 0
        self._segmenters: dict[str, Segmenter] = {}
        self._utt_ids = itertools.count(1)
        self._current: dict[str, int] = {}  # source → id of the utterance in progress
        self._latest_job: dict[int, int] = {}  # utterance → latest submitted job generation
        self._finalized: set[int] = set()
        self._gen = itertools.count(1)
        self._last_audio_ms: dict[str, int] = {}

    def last_audio_ms(self, source: str) -> int | None:
        """End of the most recent audio received for `source` (session clock)."""
        return self._last_audio_ms.get(source)

    def speaking(self, source: str) -> bool:
        seg = self._segmenters.get(source)
        return bool(seg and seg.active)

    def start(self) -> None:
        s = self.settings.get().stt
        self.engine.configure(s.model.value, s.device, s.compute_type)
        self.engine.preload()
        self.loop = asyncio.get_running_loop()
        if self.enabled:
            return  # already listening (e.g. live session + mock voice)
        self._segmenters.clear()
        self._current.clear()
        self.guard.reset()
        self.enabled, self.paused = True, False
        if self.status:
            self._watch_task = self.loop.create_task(self._watch_capture())

    def stop(self) -> None:
        for src, seg in list(self._segmenters.items()):
            for u in seg.flush():
                self._submit(src, u)
        self.enabled = False
        if self._watch_task:
            self._watch_task.cancel()
            self._watch_task = None
        if self.status:
            for src in list(self._last_frame_at):
                self.status.set_capturing(src, False)
        self._last_frame_at.clear()

    async def _watch_capture(self) -> None:
        """Report a source as no longer capturing when its frames stop."""
        with contextlib.suppress(asyncio.CancelledError):
            while True:
                await asyncio.sleep(0.5)
                now = time.monotonic()
                for src, at in list(self._last_frame_at.items()):
                    if now - at > CAPTURE_IDLE_S and self.status:
                        self.status.set_capturing(src, False)

    def _report_transcribing(self, source: str | None = None) -> None:
        if self.status:
            speaking = any(s.active for s in self._segmenters.values())
            self.status.set_transcribing(self._pending_finals + (1 if speaking else 0), self.engine.queue_depth, source)

    def set_paused(self, paused: bool) -> None:
        self.paused = paused
        if paused:
            for seg in self._segmenters.values():
                seg.reset()  # never join speech across a pause
            self._current.clear()

    def ingest(self, frame: AudioFrame) -> None:
        if not self.enabled or self.paused:
            return
        self.frames += 1
        admitted = self.guard.admit(frame)
        if admitted is None:  # repeated / out-of-order frame
            if self.status:
                self.status.count_drop("frames")
            return
        frame = admitted
        self._last_frame_at[frame.source] = time.monotonic()
        if self.status:
            self.status.set_capturing(frame.source, True)
        self._last_audio_ms[frame.source] = (frame.start_us + frame.duration_us) // 1000
        seg = self._segmenters.setdefault(frame.source, Segmenter())
        for u in seg.feed(frame.as_float32(), frame.start_us, frame.discontinuity):
            self._submit(frame.source, u)
        self._report_transcribing(frame.source)

    def _submit(self, source: str, u: Utterance) -> None:
        if u.kind == "partial" or source not in self._current:
            self._current.setdefault(source, next(self._utt_ids))
        uid = self._current[source]
        if u.kind == "final":
            self._current.pop(source, None)
        gen = next(self._gen)
        self._latest_job[uid] = gen
        final = u.kind == "final"
        language = self.settings.get().stt.language
        loop = self.loop

        def stale() -> bool:  # a newer partial/final for this utterance supersedes a partial
            return not final and self._latest_job.get(uid) != gen

        def done(t: Transcript | None, err: Exception | None) -> None:
            if loop is None:
                return
            loop.call_soon_threadsafe(self._deliver, source, uid, u, final, t, err)

        def dropped() -> None:  # evicted from the full whisper queue (may run on any thread)
            if loop is not None:
                loop.call_soon_threadsafe(self._dropped, source, uid, u, final)

        if final:
            self._pending_finals += 1
        self.engine.submit(u.audio, final=final, interviewer=source == "system", language=language,
                           on_done=done, stale=stale, on_drop=dropped)
        self._report_transcribing(source)

    def _dropped(self, source: str, uid: int, u: Utterance, final: bool) -> None:
        if not final:
            if self.status:
                self.status.count_drop("partials")
            return
        if self.status:
            self.status.count_drop("finals")
            secs = (u.end_us - u.start_us) / 1e6
            who = "the interviewer's" if source == "system" else "your"
            self.status.error("queue", f"Transcription fell behind, so {secs:.0f} s of {who} speech was skipped. "
                                       "A smaller speech model or a GPU will keep up better.", "overflow")
        self._pending_finals = max(0, self._pending_finals - 1)
        # Close the utterance so captions and turn-taking move on.
        self._deliver(source, uid, u, True, None, None, dropped=True)
        self._report_transcribing(source)

    def _deliver(self, source: str, uid: int, u: Utterance, final: bool, t: Transcript | None, err: Exception | None,
                 dropped: bool = False) -> None:
        if final and not dropped:
            self._pending_finals = max(0, self._pending_finals - 1)
            self._report_transcribing(source)
        if err is not None:
            msg = str(err)
            now = time.monotonic()
            # A model that can't load fails every queued utterance the same way: report it once per 30 s.
            if msg != self._last_error[0] or now - self._last_error[1] > ERROR_REPEAT_S:
                self._last_error = (msg, now)
                self.emit({"type": "stt.error", "data": {"message": msg}})
                if self.status:
                    self.status.error("transcription", msg)
            if final:
                self.emit({"type": "transcript.final", "data": {
                    "utteranceId": uid, "source": source, "speaker": SPEAKER.get(source, source), "text": "",
                    "language": None, "startMs": u.start_us // 1000, "endMs": u.end_us // 1000, "empty": True}})
            return
        if not final and uid in self._finalized:
            return  # utterance already finalised; drop a late partial
        if final and uid in self._finalized:
            return  # never deliver the same utterance twice
        if final:
            self._finalized.add(uid)
            self._latest_job.pop(uid, None)
            if len(self._finalized) > 1000:
                self._finalized = set(sorted(self._finalized)[-200:])
        self.emit({
            "type": "transcript.final" if final else "transcript.partial",
            "data": {
                "utteranceId": uid,
                "source": source,
                "speaker": SPEAKER.get(source, source),
                "text": t.text if t else "",
                "language": t.language if t else None,
                "startMs": u.start_us // 1000,
                "endMs": u.end_us // 1000,
                "empty": t is None,
                **({"dropped": True} if dropped else {}),
            },
        })
