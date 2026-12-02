# Roadmap

| Phase | Scope | Status |
|---|---|---|
| 1 Foundation | Tauri shell + tray; Python/FastAPI sidecar (supervised, token-auth, frozen with PyInstaller); SQLite schema + migrations; settings, sessions, delete-one/delete-all; OS-keychain keys; cloud-consent gate; mic capture + meter; shadcn/Tailwind UI; tests; CI | ✅ Done (rev 2, spec §2) |
| 2 Cross-platform audio (spec §3) | Common adapter interface; macOS CoreAudio + ScreenCaptureKit, Windows WASAPI + loopback, Linux PipeWire/PulseAudio/ALSA; 16 kHz mono PCM16 timestamped chunks per source; pause/resume; levels; disconnect detection & recovery; permissions; Audio page with test buttons | ✅ Done |
| 3 Transcription | Stream chunks to the backend; VAD; faster-whisper partial/final segments, auto language; separate mic/system transcripts; live transcript view | Next |
| 4 Live copilot | Provider abstraction; Ollama (models, status, streaming); OpenAI Responses API (streaming, test, usage); question detection; context mgmt; answer panel; overlay window; global shortcuts | |
| 5 Mock interviews | Interviewer engine, question banks, evaluation & scoring, analytics (Recharts) | |
| 5 Polish & ship | Onboarding, export, accessibility, signing/notarization, auto-update | |

## Phase 1 acceptance (rev 2)

- [x] Release `.app` builds with the bundled sidecar; it starts with no Python installed (backend ready in 0.26 s)
- [x] Backend crash → automatic restart (~1.2 s); app exit → no orphan processes
- [x] SQLite schema for settings, sessions, transcripts, answers, mock questions, evaluations, with cascade deletes
- [x] Legacy rev-1 `settings.json` imported once
- [x] Defaults: Ollama on localhost, Whisper `small`, language auto-detect
- [x] Cloud consent requires confirmation, is timestamped by the server, and is enforced by `assert_may_send`
- [x] API keys never reach disk, HTTP or the UI
- [x] Tests: Rust 10 (+1 hardware), Python 21, frontend 12. Clippy `-D warnings` clean

## Phase 2 acceptance (spec §3)

- [x] One `AudioBackend` interface with separate native adapters for macOS, Windows and Linux
- [x] Discover devices; pick a mic and a system source; choose mic only, system only or both
- [x] Start, stop, pause, resume; levels at 20 Hz per source
- [x] 16 kHz mono PCM16 chunks with configurable duration, timestamped and tagged by source, never mixed
- [x] Errors, disconnects and device changes are detected and recovered; permission denial affects only its own source
- [x] Linux: native PipeWire (opt-in), PulseAudio protocol (also covers pipewire-pulse), ALSA fallback. All verified against real servers.
- [x] macOS: mic permission and Screen & System Audio Recording permission, with denial, revocation and restart-required handling
- [x] Windows: WASAPI mic plus loopback on the default or a selected output (type-checked; real hardware pending)
- [x] Audio page shows device, availability, level, permission and capture status; test buttons; troubleshooting when system audio is unavailable

## Phase 3–4 acceptance (spec §4)

- [x] Live: choose sources, provider and context (resume upload: PDF, DOCX or TXT) → Start (requires an "I'm permitted" acknowledgement)
- [x] Local faster-whisper transcription with speaker/source labels and timestamps. Verified on real speech in English and Spanish, including through the frozen backend.
- [x] Question detection (tested on 16 phrasing cases), with auto-answer streamed into the dashboard and the floating window
- [x] Answer panel: provider, status, copy, regenerate, shorter, more detail. Typed questions and "Answer this".
- [x] Bottom controls: start, pause, resume, stop, session settings. Visible capture indicator and timer.
- [x] Floating window: always on top, resizable, draggable, opacity, copy, hide, ⌘/Ctrl+Shift+Space, closes independently. Never hidden from capture.
- [x] Mock: categories, experience, duration, difficulty, optional resume, AI-planned questions, text or voice answers, per-answer evaluation (score, strengths, weaknesses, missing points, improved answer, follow-up), final report (overall, technical, communication, strongest and weakest topics, study plan)
- [x] Report numbers are computed in code; speech characteristics are explicitly not measured
- [ ] Run against a real Ollama model and a real OpenAI key (needs your setup)

## Real-time processing (spec §7)

- [x] Non-blocking capture; bounded queues at every hop (uplink, Whisper jobs, UI clients) with overflow policies that drop the least valuable work first and report it
- [x] Configurable chunk size; transcript timestamps preserved end to end; partials replaced by finals
- [x] No duplicate segments (frame guard, once-per-utterance finals, transcript store with mic-echo suppression)
- [x] Outdated answers cancelled; one answer per question (repeats reuse the existing answer)
- [x] Separate status events: capturing, transcribing, detecting, generating, completed, error; stage strip in Live and the floating window
- [ ] Measure echo suppression on real laptop-speaker recordings and tune the thresholds

## UI and design (spec §8)

- [x] Dark-first theme, restrained tokens (one accent), calm motion that respects reduced motion
- [x] Reusable primitives (`components/ds.tsx`): Page, Section, Panel, SettingRow, StatusDot, EmptyState
- [x] Navigation: Dashboard, Live Interview, Mock Interview, Interview History, Resume, AI Providers, Audio Settings, General Settings
- [x] Dashboard: welcome, start live or mock, provider, audio and local model status, recent sessions
- [ ] Move the remaining card-based pages (Live setup, Mock, Resume) fully onto the primitives; visual QA at small window sizes

## AI response engine (spec §6)

- [x] `app/ai/` layout: base, manager, ollama_provider, openai_provider, prompts, streaming. Both providers implement the same interface
- [x] Streaming; configurable model, temperature (where supported) and request timeout; retries with backoff and `Retry-After`; cancellation (Stop answer, `POST /ai/cancel`); health checks with latency; clear errors; token usage for streamed and JSON calls
- [x] Answer guidelines: conversational, spoken-friendly, accurate, concise by default, grounded in resume and conversation, never invents personal experience
- [x] Styles: concise, short, detailed, STAR, technical, example (live answer panel and resume practice)
- [ ] Check answer quality against real Ollama and OpenAI models

## Resume and personal context (spec §5)

- [x] Upload PDF, DOCX or TXT, or paste text; extraction and structuring happen locally (no model, no network)
- [x] Structured profile (headline, summary, skills, roles, projects, education, certifications, other) that the user can edit, plus an editable raw text with optional re-extraction
- [x] Contact details are never extracted; the name and contact info never go into prompts; the raw-text fallback is redacted
- [x] Resume-context service: renders the projects and roles most relevant to each question; live answers show which ones were used
- [x] Practice: tell me about yourself, explain a project, a technical challenge, a technology, or experience. Talking points, follow-ups and "fill these in" gaps
- [x] Questions generated from the resume, plus a "Resume Deep Dive" mock interview category
- [x] Separate, server-timestamped resume consent for cloud providers, enforced at the provider choke point; without it, cloud prompts leave the resume out and resume-only tools refuse
- [ ] Tune extraction on a corpus of real resumes (layouts with columns and tables, scanned PDFs aren't supported)
