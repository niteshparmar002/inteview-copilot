# Interview Copilot — Architecture

_Revision 4 · 2026-12-02 · spec §2 Technology Stack, §3 Cross-Platform Audio, §4 Main Application Features_

Revision 1 used a Rust-only core (JSON settings, Anthropic/Deepgram placeholders).
Spec §2 calls for a Python/FastAPI backend, SQLite, faster-whisper and
Ollama + OpenAI. Phase 1 was migrated to that stack. Nothing that already
worked was dropped: mic capture, the keychain and the level meter were kept,
and the old `settings.json` is imported into SQLite once on first start.

## 1. Process model

```
┌──────────────────────── Tauri shell (Rust) ─────────────────────────┐
│ windows · tray · lifecycle · OS keychain · native audio capture     │
│ sidecar supervisor ──spawn/stdin/stdout──┐                          │
│        ▲  Tauri commands/events          │                          │
│  ┌─────┴──────────────────────┐          ▼                          │
│  │ WebView: React + TS + Vite │   ┌──────────────────────────────┐  │
│  │ shadcn/ui · Tailwind v4    │──▶│ Python sidecar (FastAPI)     │  │
│  │ TanStack Query · Zustand   │   │ 127.0.0.1:<random>, token    │  │
│  └────────────────────────────┘   │ REST + WebSocket             │  │
│          REST + WS (bearer)        │ SQLite · STT · AI · sessions │  │
│                                    └──────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────┘
```

| Concern | Owner | Why |
|---|---|---|
| Windows, tray, shortcuts, overlay, lifecycle, updates | Rust (Tauri) | Native APIs (spec §2) |
| Audio **capture** (mic + system loopback) | Rust | See ADR-3 |
| API keys at rest | Rust → OS keychain | See ADR-4 |
| Audio **processing**, STT, AI, question detection, context, mock engine, sessions, DB | Python | Spec §2 |
| UI, state, high-frequency rendering | React | Spec §2 |

## 2. Sidecar protocol (ADR-1)

* Rust spawns the backend with `IC_DATA_DIR` (OS app-data dir) and `IC_TOKEN`
  (a 256-bit random value from the OS RNG, generated fresh each launch).
* The backend binds **127.0.0.1:0**, so the OS assigns a free port (no
  port-picking race), and prints one line: `{"event":"ready","port":N}`.
* **stdin** is a private control channel (Rust → Python). It is used today
  to push API keys. When stdin closes (EOF), the backend exits, so it can
  never outlive the app, even if the app crashes or is force-killed.
  (Verified: no orphaned processes.)
* stderr → Rust `tracing` logs; the last 30 lines are shown in the UI when
  the backend fails.
* Supervisor: on an unexpected exit it restarts with backoff of 1 s, 2 s,
  then 4 s. After 3 failed attempts it reports a crash with a "Restart
  engine" button. (Verified: SIGKILL → back up in ~1.2 s.)
* Dev builds run `backend/.venv` Python. Release builds run the
  PyInstaller one-folder bundle shipped in app resources. Users never
  install Python.
  `IC_BACKEND_CMD` overrides the launch command for debugging.

## 3. Security model (ADR-2)

* Backend listens on loopback only. Every REST call needs
  `Authorization: Bearer <token>`. The WebSocket takes `?token=`, because
  browsers can't set headers on WebSockets. Tokens are compared in
  constant time.
* CORS is limited to the Tauri origins and the Vite dev server. CSP
  `connect-src` allows only `127.0.0.1` HTTP and WebSocket.
* The FastAPI docs and OpenAPI UI are disabled.

## 4. Cross-platform audio (ADR-3, spec §3)

Capture is native Rust in the shell; audio *processing* for transcription
(VAD, STT) is Python's job. System-audio loopback needs each OS's own APIs,
which Python's PortAudio bindings can't do portably.

### 4.1 One interface, three native adapters

`audio/backend.rs` defines `AudioBackend`, which every OS implements:
discover devices, defaults, system-audio support (with the reason and
troubleshooting when it's unavailable), permission status/request, privacy
settings deep link, and `open(source, device) → stream` with pause/resume
and a fault callback. Adapters deliver **mono f32 at the native rate** to a
real-time-safe sink; everything after that is shared code.

| | Microphone | System audio | Permissions |
|---|---|---|---|
| **macOS 13+** | CoreAudio | **ScreenCaptureKit** (mixed system output; 48 kHz stereo) | Mic: AVFoundation status/request. System: Screen & System Audio Recording (`CGPreflight/RequestScreenCaptureAccess`). Takes effect after an app **restart**, which is reported to the UI. Revocation mid-stream → `did_stop_with_error` → permission fault. |
| **Windows 10/11** | WASAPI (any capture endpoint) | **WASAPI loopback** on any render endpoint (default or user-selected) | Mic consent can't be queried reliably by desktop apps → reported as "checked on start"; `E_ACCESSDENIED` becomes a permission error with a link to `ms-settings:privacy-microphone`. |
| **Linux** | PipeWire / PulseAudio / ALSA source | PipeWire sink capture (`stream.capture.sink`) or PulseAudio `*.monitor` source | None at OS level (sandbox socket access noted in troubleshooting). |

**Linux server selection** happens at runtime: native PipeWire (if compiled
in) → PulseAudio protocol → ALSA. Two things to know:

* **The default build talks the PulseAudio protocol.** This is a pure-Rust
  client with no native library. It works on real PulseAudio *and* on
  PipeWire through `pipewire-pulse`.
* **Native PipeWire is opt-in.** It's the `native-pipewire` cargo feature,
  because it links `libpipewire ≥ 0.3.53`. Ubuntu 22.04 ships 0.3.48, so
  making it the default would stop the app launching there. Build with it
  for newer distros (Debian 12+, Ubuntu 23.04+, Fedora 36+).
* **With ALSA only**, the UI explains that system audio is unavailable and
  how to fix it.
* **PulseAudio buffers:** its record buffer defaults to about 2 s, so
  capture asks for 20 ms buffers on that path.

### 4.2 Engine (shared by all platforms)

```
adapter callback ──mono f32──▶ lock-free SPSC ring (never blocks the OS audio thread)
   per-source worker (10 ms poll):
     windowed-sinc resampler → 16 kHz → PCM16 → fixed chunks (20–2000 ms, default 100)
     timestamp each chunk on a shared session clock; 20 Hz level events
     chunk taps → STT stream (next phase), self-tests
   device watcher (2 s): hot-plug, default-device changes, selected device returning
```

* **Format:** 16 kHz, mono, PCM16. A configurable chunk duration.
  Every chunk carries:
  * `source` (mic/system)
  * `seq`
  * `start_us` (shared session clock)
  * `wall_clock_ms`
  * a `discontinuity` flag
* **Mic and system audio are never mixed.** Each source has its own
  worker, ring buffer and sequence numbers.
* **Timeline:** start times are computed by counting samples, so they
  don't drift. The timeline re-anchors to the real clock after a pause,
  a reconnect or ring overflow, and the next chunk is flagged as a
  discontinuity.
* **Pause/resume:** the device is paused (ScreenCaptureKit discards
  samples instead), a partial chunk is dropped, and buffered audio is
  thrown away on resume.
* **Recovery:**
  * A disconnect or invalidated stream reconnects automatically (backoff
    from 0.5 s up to 5 s).
  * If the selected device is missing, the default is used (`usedFallback`),
    and the selected device is switched back in when it returns.
  * Following the OS default switches automatically when the default changes.
  * A permission denial parks only that source until the user acts; the
    other source keeps running.
* **Wire format** for streaming chunks to the backend: 40-byte header plus
  little-endian i16 samples (`AudioChunk::encode`, mirrored in
  `backend/app/audio_frames.py`). A golden-bytes test proves the Rust
  encoder and the Python decoder agree.

### 4.3 Test audio

* **Microphone test:** records 3 s through the full pipeline, reports
  levels, and plays the recording back.
* **System audio test:** plays a quiet 660 Hz tone (−24 dBFS) and checks
  that the system source hears it (Goertzel tone detection). This proves
  loopback works end to end, not just that the device opened.

### 4.4 Verification matrix

| Platform | What was verified |
|---|---|
| macOS 26 (arm64) | Real mic through the engine (20 chunks/2 s, room noise). ScreenCaptureKit path reports the missing permission correctly while mic keeps running. **SCK capture itself needs the user to grant Screen & System Audio Recording — not yet exercised.** |
| Linux (Debian 12 container, real servers + virtual devices) | Mic tone captured at the exact fed level, and the system-audio self-test tone detected, on: PipeWire via pipewire-pulse (default build), native PipeWire, PulseAudio. A native build on a PulseAudio-only server falls back correctly. Runs in CI (`scripts/linux-audio-e2e.sh`). |
| Windows | Adapter type-checks and passes clippy (`IC_CROSS_CHECK=1 cargo clippy --target x86_64-pc-windows-msvc`); CI builds and tests on `windows-latest`. **Not yet run on real Windows hardware.** |
| All | Engine tests against a synthetic adapter: dual-source separation and timing, pause/resume, reconnect, per-source permission isolation, device fallback. |

## 4b. Live interview pipeline (spec §4, Mode A)

```
Rust engine ──ICA1 frames (16 kHz PCM16, per source)──▶ /ws/audio (loopback, token)
  → per-source Segmenter (adaptive VAD: min-statistics noise floor, 700 ms end-of-speech,
    300 ms pre-roll, 20 s cap, partials every 1.5 s)
  → WhisperEngine (one thread; priority finals > partials, interviewer > you;
    stale partials dropped; hallucination filter; language=None → auto-detect)
  → transcript.partial / transcript.final events (+ SQLite when history is on)
  → LiveManager: interviewer finals → TurnBuffer; a turn closes after 0.9 s of
    interviewer silence *in audio time* (lagging transcription can't merge turns,
    and if the silence has already arrived the turn closes at once)
  → question.detect() (punctuation in any language + English interrogatives and
    prompts, minus small talk) → answer stream (newest question cancels older)
  → answer.started / answer.delta (batched ~60 ms) / answer.done|error → main
    window + floating window
```

* **Answer controls:** regenerate, shorter, more detail, and "Answer this"
  on any transcript line. You can also type a question. All of these call
  `POST /live/ask` with a style. The prompt contains the job description,
  the resume context (§4e), the last about 2.5k characters of transcript, and
  the question. It must answer in the question's language and never invent
  employers or numbers.
* **Floating window:** a second Tauri window (`overlay`).
  * Always on top, undecorated and transparent; opacity is a CSS alpha
    slider (needs `macos-private-api` on macOS).
  * Draggable by its header, resizable from a corner grip.
  * Copy and hide buttons, and a global shortcut (⌘/Ctrl+Shift+Space).
  * Closing it doesn't affect the session; closing the main window quits
    the app.
  * **It is never content-protected or hidden from screen capture, and it
    always shows recording status.** Start requires an explicit "I'm
    permitted…" acknowledgement. The capture bar stays visible with Stop
    one click away.

Measured on an M-series Mac (CPU, `small`, int8): about 19 s of speech took
6.5 s to transcribe. With real-time pacing, the pipeline settles about 1 s
after the speaker stops. Test speech in English and Spanish was transcribed
correctly, and Spanish was auto-detected.

## 4b′. Real-time processing (spec §7)

```
Mic ─┐                          (Rust, never blocks)
     ├─ capture callback ─▶ lock-free ring ─▶ pump thread: 16 kHz PCM16 chunks (chunkMs, 20–2000 ms),
Sys ─┘                                         seq + session-clock timestamps per source
        ─▶ uplink: bounded sync_channel(512), try_send; full → frame dropped and counted
        ─▶ /ws/audio ─▶ FrameGuard (drop repeated/out-of-order seq, trim overlap)
        ─▶ per-source Segmenter (VAD; partial every 1.5 s, final at end of speech)
        ─▶ WhisperEngine: one thread, bounded JobQueue(32), priority
           interviewer final > your final > interviewer partial > your partial; stale partials skipped
        ─▶ TranscriptStore (ordered by audio time; drops re-delivery, repeats, mic echo)
        ─▶ TurnBuffer ─▶ question detection ─▶ context (resume, job description, recent transcript)
        ─▶ ProviderManager stream ─▶ answer.delta (batched ~60 ms)
        ─▶ EventHub: per-client bounded queue + writer task ─▶ main window / overlay
```

| Requirement | Where |
|---|---|
| Non-blocking capture | The audio callback only writes to a lock-free ring buffer; chunking runs on the pump thread; the uplink uses `try_send`. Nothing upstream waits on transcription or AI |
| Bounded queues | Uplink 512 frames; Whisper `JobQueue` 32 jobs; each UI client 512 events. AI requests are one at a time per live session |
| Configurable chunk size | `settings.audio.chunkMs` (Audio settings → Chunk duration) |
| Overflow | Uplink: drop and count. Whisper: evict the least important job (partials, then your speech, oldest first); a dropped final still closes its utterance (`dropped: true`) and raises `pipeline.error` (`where: "queue"`). UI clients: drop captions and status first; a client full of answer text is disconnected (1013) and resyncs from `/live/state` |
| Outdated AI requests | A newer question, Stop answer or stopping the session cancels the running answer (and its HTTP request). An answer cancelled before it starts is still closed |
| One answer per question | A question ≥ 0.9 word-similar to one answered in the last 120 s, with the same style and model, reuses that answer (`answer.reused`). An explicit regenerate makes a new one (double clicks within 1 s are ignored) |
| Timestamps | Every segment keeps its audio-clock `startMs`/`endMs`; the store and the UI order lines by audio time, not arrival |
| Partial transcripts | Partials carry the utterance id and are replaced by the final; late partials are dropped; skipped finals clear the caption |
| Duplicate segments | `FrameGuard` (audio), a once-per-utterance final, and `TranscriptStore`: same utterance id, same-source repeat, and **echo** (a mic segment overlapping an interviewer segment ±1.5 s with ≥ 0.72 similarity is dropped; an echo that arrived first is retracted with `transcript.removed`) |

**Status events** (`app/pipeline/status.py`), each a separate type:
`pipeline.capturing`, `pipeline.transcribing`, `pipeline.detecting`,
`pipeline.generating`, `pipeline.completed` and `pipeline.error`. Each is
sent on change, not per frame. `/live/state` includes a `pipeline`
snapshot, and `GET /pipeline/status` adds queue, drop and client counters
for diagnostics. The Live page shows them as a stage strip, and the
floating window as a single line.

## 4c. AI response engine (spec §2, §6)

`app/ai/` contains:

* `base.py`: the `LLMProvider` interface, `Message`, `ProviderError` and
  `RequestOptions`.
* `streaming.py`: `StreamResult`/`Usage`, and SSE and NDJSON readers.
* `ollama_provider.py` and `openai_provider.py`.
* `manager.py`: `ProviderManager`.
* `prompts.py`.

Both providers implement the same interface (a test checks the
signatures): `stream_text`, `complete_json` (schema-constrained),
`list_models` and `health`. Each takes `max_tokens`, `temperature` and a
`StreamResult` that collects usage and the model name. A provider makes
exactly one HTTP call per method and turns failures into a `ProviderError`
with an actionable message, a `kind` and `retryable`/`retry_after`.

`ProviderManager` applies the same policy to every provider:

| Concern | Behaviour |
|---|---|
| Consent | `for_content()` calls `assert_may_send` (cloud and resume consent) before any content is sent |
| Model | `settings.ai.{ollama,openai}.model`; a missing or uninstalled model gives a `config` or `model` error that says how to fix it |
| Temperature | `settings.ai.temperature` (default 0.4), overridable per call; JSON calls are capped at 0.3. OpenAI reasoning models (`o*`, `gpt-5*`) don't get it, and a model that rejects it at runtime is retried once without it and remembered |
| Timeout | `settings.ai.timeoutS` (default 60 s) for connecting and for the gap between response chunks; reported as a `timeout` error (HTTP 504) |
| Retries | `settings.ai.maxRetries` (default 2) for connection errors, timeouts, 429 and 5xx. Backoff is 0.5 s · 2ⁿ ± 25 %, at most 8 s, and at least `Retry-After`. **A stream is never retried after its first delta.** Malformed JSON always gets one more try. Quota, auth and model errors are never retried. The final error says how many attempts were made |
| Cancellation | Cancelling the consuming task (a newer question, Stop answer, live stop) or calling `cancel_all()` (`POST /ai/cancel`) closes the HTTP response. JSON calls run in an inner task, so `cancel_all()` produces a `cancelled` error instead of killing the request handler |
| Health | `health()` / `GET /providers/{id}/health`: reachable, model available, version, latency and temperature support. It never sends interview content, and the last result is kept in stats |
| Usage | Input and output tokens from both stream and JSON calls (Ollama `prompt_eval_count`/`eval_count`, OpenAI `usage`); per-provider totals plus request, error, retry and cancellation counts |

* **Ollama:** `/api/chat` with NDJSON streaming, structured output via
  `format: <JSON schema>`, and models from `/api/tags`.
* **OpenAI:** the Responses API over plain HTTP, using SSE
  `response.output_text.delta` events and `text.format` with a strict
  `json_schema`. `insufficient_quota` is explained as API billing, which is
  separate from ChatGPT.

**Answer guidelines** (`prompts.ANSWER_GUIDELINES`):

* Answers are first person and conversational, easy to say aloud (no
  markdown headings or tables), technically accurate and specific to this
  question, role and background rather than generic.
* They **never claim experience, employers, projects or numbers that aren't
  in the resume or the conversation.** Without a fitting experience, the
  model answers from general knowledge or leaves a `[placeholder]`. The
  context block says explicitly when no resume was given, or when it was
  withheld.
* Styles (`ANSWER_STYLES`, each with its own instruction and token budget):

| Style | Budget |
|---|---|
| **Concise** (default) | 400 |
| Short | 140 |
| Detailed | 900 |
| STAR | 800 |
| Technical | 900 |
| Example | 700 |

* The old `"shorter"` style is accepted as `short`.

## 4d. Mock interviews (spec §4, Mode B)

`MockEngine`:
1. Plans N questions (duration ÷ 4, between 3 and 15), each with a topic and
   the key points a strong answer covers.
2. Evaluates each answer against seven criteria scored 0–10, plus an
   overall score, strengths, weaknesses, missing points and an improved
   answer.
3. Inserts at most one follow-up per planned question.
4. Writes the final report.

**Every number in the report is computed by our code**, not the model:
overall, technical and communication scores, per-criterion and per-topic
averages, and strongest and weakest topics. The model only writes the
narrative and the study plan.

**What is and isn't measured:** prompts and the report state that only the
content of the answer is assessed. Tone, pace and filler words are not
measured, because they aren't captured. Voice answers reuse the local
transcription (mic only) and can be edited before submitting. With history
turned off, the session is deleted once the report has been produced.

## 4e. Resume context (spec §5)

`app/resume/` holds `models.py` (the profile), `parser.py`, `render.py` and
`service.py` (`ResumeContextService`).

```
PDF / DOCX / TXT ──documents.extract_text (local)──▶ resume_text
  └─ parser.parse_resume (local heuristics, no model) ─▶ ResumeProfile (JSON in contexts.resume_profile)
       user edits ─▶ PUT …/resume/profile (resume_profile_edited = 1)
  render.resume_for_prompt(ctx, allowed, focus=question)
       → "used": headline, summary, the projects/roles most relevant to the
         question in full, then the rest abbreviated, skills, education …
       → "withheld": a note telling the model not to invent resume details
```

* **Local extraction.** Section headings are matched against an alias table.
  Entries are grouped by bullets and date ranges, and technologies are matched
  against a vocabulary. Wrapped PDF lines are joined back together. The result
  is a first draft that the user reviews on the Resume page. **Contact details
  are recognised only so they can be left out:** the profile has no email,
  phone or link fields. The name is stored for display but never rendered into
  a prompt.
* **Fallback.** If extraction finds no roles or projects and the user hasn't
  edited the profile, prompts get the raw text with emails, phone numbers,
  links and the name redacted.
* **Relevance.** Projects and roles are scored against the question: a named
  project, company or title scores 5, a shared technology 2, and a shared word
  0.5. Up to three entries above 1.5 are included in full under "Most relevant
  to this question". Live answers report these as `resumeFocus`.
* **Coaching.** `POST …/resume/prepare` returns an answer, talking points,
  likely follow-ups and `gaps`, for an introduction, a project, a technical
  challenge, a technology or professional experience. Gaps are details the
  resume lacks; the model writes a [placeholder] for each instead of inventing
  it. `POST …/resume/questions` generates questions about the resume, and the
  mock category "Resume Deep Dive" plans a whole interview from it.
* Contexts saved before schema v3 get their profile extracted lazily on read.

## 5. Secrets (ADR-4)

* Keys are stored in the OS keychain (`keyring` crate): Keychain on
  macOS, Credential Manager on Windows, Secret Service on Linux.
* The UI can **set**, **delete** and ask **is one configured?**. It can
  never read a key back.
* Rust sends keys to the backend over stdin. The backend keeps them in
  memory only. `repr()` hides them, and no endpoint returns them
  (covered by tests).
* Ollama needs no key.

## 6. Privacy and cloud consent (ADR-5)

* Default provider is **Ollama on localhost**. Out of the box, no
  interview content leaves the machine.
* `app/privacy.py::assert_may_send()` is the single check every provider
  adapter must call before sending anything. Cloud = OpenAI, any unknown
  provider, **or Ollama on a non-loopback host**. Without
  `privacy.cloudConsent` it raises `ConsentRequired`.
* The server sets the consent timestamp itself (the client can't forge
  it) and clears it when consent is withdrawn.
* The disclosure text shown in the UI comes from the backend constant
  that sits next to the enforcement code, so the two can't drift apart.
* Raw audio is never sent to cloud AI.
* **The resume has its own consent** (`privacy.resumeCloudConsent`). It only
  counts together with `cloudConsent`: withdrawing cloud consent clears it,
  and the server stamps its time. `may_send_resume()` decides whether resume
  content may go to the active provider. Every send that contains resume
  content passes `resume=True` through `ProviderManager.stream/json →
  for_content → assert_may_send`, so the same choke point enforces it.
  Without it:
  * Live answers and normal mock plans still work, but their prompts say the
    resume was withheld.
  * Resume-only tools (prepare, questions, Resume Deep Dive) return 403
    `consent` instead of sending a hollow prompt.
  * The UI explains this on the Resume page, in the context picker and under
    each live answer.

## 7. Data (ADR-6)

SQLite (stdlib `sqlite3`) at `<app-data>/interview-copilot.db`, in WAL mode
with foreign keys on.

* **Migrations** are forward-only and append-only, tracked by `PRAGMA user_version`.
* **Tables:**
  * `settings` holds one JSON document. Every field has a default and
    unknown fields are ignored. A corrupt row falls back to defaults.
  * `sessions` has `transcript_segments` (with a `source` of mic/system,
    speaker, language and timestamps), `answers`, `mock_questions` and
    `evaluations` underneath it. All are `ON DELETE CASCADE`.
* **Deletion:**
  * Delete one session → its whole subtree is removed.
  * Delete all → every session, then a WAL checkpoint and `VACUUM`, so
    deleted text doesn't linger in free pages.
  * Settings and API keys are kept.

## 8. Frontend (ADR-7)

* Spec §2 libraries in use:
  * Tailwind v4 and shadcn/ui (Radix, Nova preset)
  * Lucide icons
  * TanStack Query for backend data, with optimistic settings updates
    and rollback
  * Zustand for shell/backend state
  * Recharts for mock-interview reports (code-split)
* The Geist font is bundled locally, so the app works offline.
* **High-frequency updates bypass React state.** The level meter writes
  to the DOM inside `requestAnimationFrame` and re-renders only when
  the quality bucket changes. Transcript and answer-token streams in
  later phases follow the same pattern, using a store plus a
  virtualised list.
* WebSocket events update the query cache directly
  (`settings.updated`, `sessions.changed`). When the backend comes back
  on a new port or token, the socket reconnects and all queries refresh.

### Design system and navigation (spec §8)

* **Dark-first.** Dark is the default theme. `<html class="dark">` is set
  in the markup, and the last chosen theme is restored from localStorage
  before the first paint (the CSP forbids inline scripts).
* **Tokens** (`src/index.css`): cool-tinted neutrals and one accent,
  `brand`, used only for the active nav item, focus rings, selection and
  live or progress states. Primary buttons stay neutral. `success` and
  `warning` are for status only. Motion is a single 220 ms page entrance
  plus hover transitions, and is turned off for reduced motion.
* **Primitives** (`src/components/ds.tsx`):
  * `Page` and `PageHeader`
  * `Section`: the title sits above the surface
  * `Panel` and `PanelRows`: the one surface style
  * `SettingRow` and `PanelBlock`
  * `StatusDot`: ok, warn, error, idle, busy and live
  * `EmptyState`

  Content is grouped with spacing and dividers rather than nested cards.
* **Navigation** (`AppSidebar`), with icons only below the `md` breakpoint:

| Group | Pages |
|---|---|
| Interview | Dashboard, Live Interview, Mock Interview, Interview History |
| Prepare | Resume |
| Settings | AI Providers, Audio Settings (capture, devices, chunk size, speech recognition), General Settings (appearance, privacy, local data) |

* **Dashboard:**
  * Welcome, then Start Live and Start Mock.
  * One status strip: the AI provider with a live health check and
    latency, audio devices and permissions, and the local Whisper model
    (with "Load now").
  * The five most recent sessions.
* **Bundle:** the dashboard is the only eagerly loaded page. Everything
  else, including the chart-heavy session dialog, is code-split.

## 9. Module map

```
src-tauri/src/  lib.rs (bootstrap, tray, exit) · commands.rs (IPC) · sidecar.rs · secrets.rs · error.rs
                audio/{types,backend,cpal_backend,engine,dsp,selftest}.rs
                audio/platform/{macos,windows,linux}.rs · audio/uplink.rs · overlay.rs
backend/app/    main.py (protocol) · api.py · features.py (REST/WS) · db.py · settings.py · sessions.py
                privacy.py · secrets.py · events.py · audio_frames.py · documents.py · contexts.py
                resume/{models,parser,render,service}.py
                stt/{segmenter,engine,service}.py
                ai/{base,streaming,ollama_provider,openai_provider,manager,prompts}.py
                pipeline/{status,transcript_store,frames}.py
                question.py · live.py · mock.py
src/            lib/{tauri,api,queries,realtime,theme,levels,audio}.ts · store/{backend,live,audio}.ts
                components/ (ds, AppSidebar, PipelineStatus, LevelMeter, BackendStatus, ui/*) · pages/*
scripts/        backend.mjs (setup | test | bundle) · linux-check.sh · linux-audio-e2e.sh
```

## 10. Known limitations / risks

* **Sidecar size:** ~190 MB (CTranslate2, onnxruntime, PyAV). The `.app` is
  ~247 MB. Whisper models download on first use and are not bundled.
* **First-launch latency on macOS:** an unsigned frozen sidecar took about
  20 s on its first run while macOS scanned the new binaries. Warm starts
  take 0.18 s. Signing and notarization (Phase 5) fix this, and the
  supervisor allows up to 90 s.
* **GPU:** faster-whisper/CTranslate2 accelerates only on NVIDIA CUDA.
  On Apple Silicon it uses the int8 CPU path. `large-v3` will be slow
  without CUDA, and the UI says so.
* **Linux:** the keychain needs a running Secret Service. Without one,
  saving a key shows an error instead of falling back to insecure
  storage. Some desktops have no tray; the app runs without one.
* **macOS minimum is 13 (Ventura).** ScreenCaptureKit audio requires it.
* **macOS system audio needs the Screen & System Audio Recording
  permission.** Users see a "screen recording" prompt even though only
  audio is captured; the UI explains this. ScreenCaptureKit records the
  mixed output of the whole system, so it can't pick a single output
  device.
* **Linux:** while other apps are recording, PipeWire may briefly list
  their capture streams as input devices.
* See §4.4 for exactly what has and hasn't run on real hardware.
* **No real LLM was exercised in development.** Ollama isn't installed and
  there was no OpenAI key, so provider behaviour is verified against
  wire-accurate fakes. Error handling against a real but missing Ollama
  *was* verified.
* **Whisper models download from Hugging Face on first use** (`small` is
  about 480 MB), so the first session needs internet access.
* **Question detection is heuristic.** It's strongest in English; other
  languages rely on Whisper's question punctuation. "Answer this" and
  typed questions cover anything it misses.
