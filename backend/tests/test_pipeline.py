"""Real-time pipeline: bounded queues and overflow, frame/segment de-duplication,
echo suppression, one answer per question, and per-stage status events."""

import asyncio
import threading

import numpy as np
import pytest

from app.audio_frames import decode_frame, encode_frame
from app.events import EventHub
from app.live import LiveStart
from app.pipeline.frames import FrameGuard
from app.pipeline.status import PipelineStatus
from app.pipeline.transcript_store import Segment, TranscriptStore
from app.stt.engine import JobQueue, _Job

from .test_segmenter_question import noise, speechlike


class Recorder:
    def __init__(self):
        self.events: list[tuple[str, object]] = []

    async def __call__(self, type_, data=None):
        self.events.append((type_, data))

    def types(self, prefix=""):
        return [t for t, _ in self.events if t.startswith(prefix)]

    def of(self, type_):
        return [d for t, d in self.events if t == type_]


async def settle():
    for _ in range(5):
        await asyncio.sleep(0)


# ── bounded whisper queue ────────────────────────────────────────────────────

def job(priority, seq, dropped):
    return _Job(priority, seq, np.zeros(1, np.float32), None, lambda *a: None, on_drop=lambda: dropped.append((priority, seq)))


def test_job_queue_evicts_least_important_first():
    q, dropped = JobQueue(maxsize=3), []
    # priority: 0 interviewer final · 1 your final · 2 interviewer partial · 3 your partial
    for p, s in [(0, 1), (3, 2), (2, 3)]:
        q.put(job(p, s, dropped))
    q.put(job(1, 4, dropped))   # full → your partial goes
    q.put(job(0, 5, dropped))   # full → interviewer partial goes
    q.put(job(3, 6, dropped))   # less important than everything queued → the new job goes
    q.put(job(1, 7, dropped))   # equal to the worst → oldest of those (your final #4) goes
    assert dropped == [(3, 2), (2, 3), (3, 6), (1, 4)] and q.dropped == 4
    assert [q.get().seq for _ in range(3)] == [1, 5, 7]


def test_preload_jobs_bypass_the_bound():
    q, dropped = JobQueue(maxsize=1), []
    q.put(job(0, 1, dropped))
    q.put(job(-1, 2, dropped))
    assert q.qsize() == 2 and dropped == []


async def test_transcription_overflow_is_reported_and_closes_the_utterance(ctx):
    gate = threading.Event()
    rec = Recorder()
    ctx.pipeline._publish = rec
    ctx.whisper._q.maxsize = 1
    real = ctx.whisper.transcribe
    ctx.whisper.transcribe = lambda audio, lang: (gate.wait(5), real(audio, lang))[1]
    events = []
    ctx.stt.emit = events.append
    ctx.stt.start()
    from app.stt.segmenter import Utterance
    utts = [Utterance("final", np.zeros(16000, np.float32), i * 2_000_000, i * 2_000_000 + 1_000_000) for i in range(4)]
    for u in utts:
        ctx.stt._submit("mic", u)
    await asyncio.sleep(0.2)
    gate.set()
    for _ in range(40):
        await asyncio.sleep(0.05)
        if len([e for e in events if e["type"] == "transcript.final"]) == 4:
            break
    finals = [e["data"] for e in events if e["type"] == "transcript.final"]
    assert len(finals) == 4 and sum(1 for f in finals if f.get("dropped")) >= 1  # every utterance is closed
    errs = rec.of("pipeline.error")
    assert errs and errs[0]["where"] == "queue" and "your speech was skipped" in errs[0]["message"]
    assert ctx.pipeline.dropped["finals"] >= 1
    ctx.stt.stop()


# ── frames ──────────────────────────────────────────────────────────────────

def frame(source, seq, start_ms, ms=100):
    return decode_frame(encode_frame(source, seq, start_ms * 1000, np.zeros(16 * ms, np.int16)))


def test_frame_guard_drops_repeats_and_trims_overlap():
    g = FrameGuard()
    assert g.admit(frame("mic", 0, 0)) is not None
    assert g.admit(frame("mic", 1, 100)) is not None
    assert g.admit(frame("mic", 1, 100)) is None            # repeated
    assert g.admit(frame("mic", 0, 50)) is not None          # seq 0 = a new capture session
    assert g.admit(frame("system", 0, 0)) is not None        # sources are independent
    f = g.admit(frame("mic", 1, 100))
    t = g.admit(frame("mic", 2, 140))                        # overlaps the previous frame by 60 ms
    assert f is not None and t is not None and t.start_us == 200_000 and len(t.samples) == 16 * 40
    assert g.admit(frame("mic", 3, 130)) is None            # 130–230 ms: entirely inside audio already seen (to 240)
    assert (g.duplicates, g.trimmed) == (2, 2)  # frames at 100 ms and 140 ms both overlapped


async def test_duplicate_frames_and_finals_are_ignored(ctx):
    events = []
    ctx.stt.emit = events.append
    ctx.stt.start()
    f = encode_frame("mic", 0, 0, np.zeros(1600, np.int16))
    ctx.stt.ingest(decode_frame(f))
    ctx.stt.ingest(decode_frame(encode_frame("mic", 1, 100_000, np.zeros(1600, np.int16))))
    ctx.stt.ingest(decode_frame(encode_frame("mic", 1, 100_000, np.zeros(1600, np.int16))))
    assert ctx.stt.guard.duplicates == 1 and ctx.pipeline.dropped["frames"] == 1

    from app.stt.engine import Transcript
    from app.stt.segmenter import Utterance
    u = Utterance("final", np.zeros(10, np.float32), 0, 1000)
    t = Transcript("hello there", "en", 0.9, 1.0, 0.1)
    ctx.stt._deliver("mic", 7, u, True, t, None)
    ctx.stt._deliver("mic", 7, u, True, t, None)
    assert len([e for e in events if e["type"] == "transcript.final"]) == 1
    ctx.stt.stop()


# ── transcript store ────────────────────────────────────────────────────────

def seg(source, text, start, end, uid):
    return Segment(source, "interviewer" if source == "system" else "you", text, start, end, uid)


def test_store_detects_redelivery_repeats_and_echo():
    st = TranscriptStore()
    q = "How would you design a rate limiter for an API?"
    assert st.check("system", q, 1000, 4000, 1).accepted
    st.add(seg("system", q, 1000, 4000, 1))
    assert st.check("system", q, 1000, 4000, 1).reason == "redelivered"
    assert st.check("system", q + "", 1100, 3900, 2).reason == "repeat"
    d = st.check("mic", "how would you design a rate limiter for an", 1200, 4100, 3)
    assert not d.accepted and d.reason == "echo" and d.duplicate_of.utterance_id == 1
    # The candidate's own (different) words at the same time are kept, and so are short replies.
    assert st.check("mic", "I'd use a token bucket per client key", 3000, 6000, 4).accepted
    assert st.check("mic", "Rate limiter?", 1500, 2000, 5).accepted


def test_store_retracts_an_echo_that_arrived_before_the_interviewer_line():
    st = TranscriptStore()
    echo = seg("mic", "tell me about a time you disagreed with your manager", 5000, 8000, 10)
    assert st.check("mic", echo.text, 5000, 8000, 10).accepted
    st.add(echo)
    d = st.check("system", "Tell me about a time you disagreed with your manager.", 4900, 7900, 11)
    assert d.accepted and d.remove == [echo]


def test_store_orders_by_audio_time_and_can_disable_echo_suppression():
    st = TranscriptStore()
    st.add(seg("system", "second", 2000, 3000, 2))
    st.add(seg("mic", "first", 0, 1000, 1))
    st.add(seg("system", "third", 4000, 5000, 3))
    assert [t for _, t in st.recent()] == ["first", "second", "third"]
    off = TranscriptStore(echo_suppression=False)
    off.add(seg("system", "what is your biggest strength", 0, 2000, 1))
    assert off.check("mic", "what is your biggest strength", 0, 2000, 2).accepted


# ── event hub back-pressure ─────────────────────────────────────────────────

class StuckSocket:
    def __init__(self):
        self.sent = []
        self.release = asyncio.Event()
        self.closed = None

    async def send_json(self, msg):
        await self.release.wait()
        self.sent.append(msg)

    async def close(self, code=1000):
        self.closed = code


async def test_slow_client_never_blocks_publishing_and_drops_low_value_events_first():
    hub = EventHub(client_queue=4)
    ws = StuckSocket()
    await hub.add(ws)
    await settle()
    await hub.publish("answer.delta", {"d": 1})          # writer task takes this and blocks on send
    await settle()
    for i in range(4):
        await hub.publish("transcript.partial", {"i": i})
    await hub.publish("answer.delta", {"d": 2})          # queue is full (4): a partial makes room
    await hub.publish("transcript.partial", {"i": 9})    # full again: another partial goes
    assert hub.dropped == 2 and hub.count == 1
    ws.release.set()
    await settle()
    kinds = [(m["type"], m["data"]) for m in ws.sent]
    assert ("answer.delta", {"d": 1}) in kinds and ("answer.delta", {"d": 2}) in kinds
    assert kinds[-1] == ("transcript.partial", {"i": 9})


async def test_client_full_of_unlosable_events_is_disconnected_to_resync():
    hub = EventHub(client_queue=2)
    ws = StuckSocket()
    await hub.add(ws)
    await settle()
    for i in range(4):
        await asyncio.wait_for(hub.publish("answer.delta", {"d": i}), 0.5)  # never blocks
    assert hub.count == 0 and hub.disconnected_slow == 1 and ws.closed == 1013


# ── live: echo, answers, status ─────────────────────────────────────────────

def final(source, text, start, end, uid):
    return {"type": "transcript.final", "data": {"utteranceId": uid, "source": source,
            "speaker": "interviewer" if source == "system" else "you", "text": text, "language": "en",
            "startMs": start, "endMs": end, "empty": False}}


async def start_live(ctx, rec, **kw):
    ctx.live.publish = rec
    ctx.pipeline._publish = rec
    await ctx.live.start(LiveStart(sources=["mic", "system"], **kw))


async def wait_answer(ctx, n=1):
    for _ in range(100):
        await asyncio.sleep(0.02)
        answers = list(ctx.live._answers)
        if len(answers) >= n and answers[-1]["status"] != "streaming":
            return answers
    raise AssertionError("answer did not finish")


async def test_mic_echo_of_the_interviewer_is_not_stored_or_answered(ctx):
    rec = Recorder()
    await start_live(ctx, rec, auto_answer=False)
    sid = ctx.live.session["id"]
    q = "Can you walk me through how you would scale a websocket service?"
    out = await ctx.live.on_transcript(final("mic", q.lower(), 1000, 4000, 1))       # echo arrives first
    assert "duplicate" not in out["data"]
    out = await ctx.live.on_transcript(final("system", q, 950, 3950, 2))
    assert out["data"]["segmentId"] is not None
    removed = rec.of("transcript.removed")
    assert removed == [{"utteranceId": 1, "source": "mic", "segmentId": removed[0]["segmentId"], "reason": "echo"}]
    out = await ctx.live.on_transcript(final("mic", q, 1000, 4000, 3))               # a later echo is dropped outright
    assert out["data"]["duplicate"] == "echo" and out["data"]["duplicateOf"] == 2
    rows = ctx.db.query("SELECT source, text FROM transcript_segments WHERE session_id = ?", (sid,))
    assert [r["source"] for r in rows] == ["system"]
    assert ctx.pipeline.dropped["echoes"] == 2
    await ctx.live.stop()


async def test_one_answer_per_question(ctx, fake_ollama):
    rec = Recorder()
    await start_live(ctx, rec)
    chats = lambda: len([r for r in fake_ollama.requests if r["path"] == "/api/chat"])  # noqa: E731
    a1 = await ctx.live.answer("How does a hash map handle collisions?", question_id=1)
    await wait_answer(ctx)
    # The interviewer repeats it (slightly differently): reused, no new request.
    a2 = await ctx.live.answer("How does a hash map handle collisions", question_id=2)
    assert a2["id"] == a1["id"] and chats() == 1 and rec.of("answer.reused")[-1]["questionId"] == 2
    # A different style, or an explicit regenerate, does make a new answer.
    a3 = await ctx.live.answer("How does a hash map handle collisions?", "short")
    await wait_answer(ctx, 2)
    a4 = await ctx.live.answer("How does a hash map handle collisions?", regenerate=True)
    await wait_answer(ctx, 3)
    assert len({a1["id"], a3["id"], a4["id"]}) == 3 and chats() == 3
    await ctx.live.stop()


async def test_a_newer_question_cancels_the_outdated_answer(ctx):
    rec = Recorder()
    await start_live(ctx, rec)
    a1 = await ctx.live.answer("What is a mutex?")
    a2 = await ctx.live.answer("What is a semaphore?")
    await wait_answer(ctx, 2)
    assert a1["status"] == "cancelled" and a2["status"] == "done"
    assert {"id": a1["id"]} in rec.of("answer.cancelled")
    await ctx.live.stop()


async def test_status_events_for_every_stage(ctx, fake_ollama):
    rec = Recorder()
    await start_live(ctx, rec)
    # Capturing + transcribing: frames arrive and speech starts.
    audio = np.concatenate([noise(400), speechlike(1200)])
    for i, off in enumerate(range(0, len(audio), 1600)):
        ctx.stt.ingest(decode_frame(encode_frame("system", i, off * 1_000_000 // 16_000, audio[off:off + 1600])))
    await settle()
    cap = rec.of("pipeline.capturing")
    assert cap and cap[0]["sources"]["system"] is True
    assert rec.of("pipeline.transcribing")[0]["active"] is True

    # Detecting: an interviewer line waits for the end of the turn, then is classified.
    await ctx.live.on_transcript(final("system", "How would you design a URL shortener?", 0, 2000, 1))
    await settle()
    assert rec.of("pipeline.detecting")[0]["state"] == "waiting"
    assert ctx.live.state()["pipeline"]["stage"] == "detecting"
    await ctx.live.close_turn()
    await wait_answer(ctx)
    await settle()
    det = rec.of("pipeline.detecting")[-1]
    assert det["state"] == "done" and det["isQuestion"] is True
    gen, done = rec.of("pipeline.generating")[0], rec.of("pipeline.completed")[0]
    assert gen["answerId"] == done["answerId"] and done["latencyMs"] is not None and done["usage"]["outputTokens"] > 0
    order = [t for t in rec.types("pipeline.") if t != "pipeline.transcribing"]
    assert order.index("pipeline.capturing") < order.index("pipeline.detecting") < order.index("pipeline.generating") < order.index("pipeline.completed")

    # Error: the provider goes away.
    fake_ollama.down = True
    await ctx.live.answer("What is CAP theorem?", regenerate=True)
    await wait_answer(ctx, 2)
    await settle()
    err = rec.of("pipeline.error")[-1]
    assert err["where"] == "answer" and err["kind"] == "connection"
    await ctx.live.stop()
    await asyncio.sleep(0)
    assert rec.of("pipeline.capturing")[-1]["sources"]["system"] is False


def test_pipeline_status_endpoint(client):
    body = client.get("/pipeline/status").json()
    assert body["stage"] == "idle"
    assert {"events", "stt", "frames", "ai", "dropped"} <= set(body)
    assert body["stt"]["dropped"] == 0 and body["events"]["dropped"] == 0
    assert client.get("/live/state").json()["pipeline"]["stage"] == "idle"


def test_status_snapshot_without_a_loop():
    st = PipelineStatus(Recorder())
    st.set_capturing("mic", True)  # no running loop: snapshot updates, nothing is scheduled
    assert st.snapshot()["stage"] == "capturing"
