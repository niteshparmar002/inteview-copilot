# Interview Copilot: Specification Status

Status of every requirement in the product and technical specification, checked against the repository on **2 December 2026**.

| Mark | Meaning |
|---|---|
| ✅ | Done: implemented and covered by automated tests (or verified by hand where noted) |
| 🟡 | Partial: implemented with a gap, or implemented but not verified on the target platform |
| ❌ | Not done |

Two caveats apply throughout:

- **AI providers have only been tested against wire-accurate fakes.** Ollama and OpenAI behaviour is implemented to their real APIs, but no real model or API key was used during development.
- **Windows has not run on real hardware.** The Windows code is type-checked and built by CI. macOS was verified on an Apple Silicon Mac. Linux audio was verified against real PipeWire and PulseAudio servers in Docker.

Related documents: [ARCHITECTURE.md](ARCHITECTURE.md) (design and decisions) and [ROADMAP.md](ROADMAP.md) (phase checklists).

---

## Summary

| § | Area | Status | Main gaps |
|---|---|---|---|
| 2 | Technology stack | ✅ | No app updater; session summaries exist for mock interviews only |
| 3 | Cross-platform audio | 🟡 | Windows not run on real hardware |
| 4 | Live assistant and mock interview | ✅ | Not run against a real LLM |
| 5 | Resume and personal context | ✅ | Extraction not tuned on real resumes |
| 6 | AI response engine | ✅ | Not run against a real LLM |
| 7 | Real-time processing | ✅ | Echo thresholds not tuned on real recordings |
| 8 | UI and design | 🟡 | Live setup, Mock and Resume not moved onto the design system; no visual QA |
| 9 | Desktop native features | 🟡 | No minimise to tray, session shortcuts, notifications or startup settings |
| 10 | Security and privacy | ✅ | |
| 11 | Project structure | 🟡 | Adapted layout; no shared API contracts |
| 12 | Packaging and distribution | 🟡 | No signing or notarisation, Intel Mac build, first-run wizard or download progress |
| 13 | Roadmap phases | 🟡 | Phases 1–6 done; 7 partial; 8 (cross-platform QA) largely not done |
| 14 | Testing | 🟡 | No Playwright tests; not tested on every target OS |
| 15 | Performance | 🟡 | Memory, CPU and capture latency not measured |
| 16 | Engineering rules | ✅ | Typed contracts are hand-mirrored, not generated |

---

## 1. Instructions

| Requirement | Status | Notes |
|---|---|---|
| Real installable desktop app (not a website) | ✅ | Tauri 2 app with installers built in CI |
| Linux support | ✅ | Audio verified against real servers in Docker |
| Windows 10 and 11 support | 🟡 | Implemented and built by CI; not run on real hardware |
| macOS support (Apple Silicon and Intel) | 🟡 | Apple Silicon verified; no Intel build |
| Inspect the repo, document decisions, build phase by phase | ✅ | `docs/ARCHITECTURE.md` (ADRs), `docs/ROADMAP.md` |

## 2. Technology stack

### Desktop (Tauri 2 + Rust)

| Requirement | Status | Notes |
|---|---|---|
| Native desktop application | ✅ | |
| Window management | ✅ | Main and overlay windows |
| Floating overlay | ✅ | |
| System tray | ✅ | Show and Quit menu; runs without a tray on desktops that lack one |
| Global keyboard shortcuts | 🟡 | Only the overlay toggle (⌘/Ctrl+Shift+Space) |
| Application lifecycle | ✅ | Clean exit, no orphaned processes |
| Native OS integration | ✅ | Keychain, audio permissions, privacy-settings deep links |
| Secure frontend communication | ✅ | Per-launch token, strict CSP, minimal capabilities |
| Start and manage the Python backend | ✅ | Supervised sidecar, restarts after a crash in about 1.2 s |
| Packaging | ✅ | `tauri build` with the frozen sidecar |
| Updates | ❌ | No updater plugin configured |

### Frontend (React + TypeScript + Vite)

| Requirement | Status | Notes |
|---|---|---|
| React, TypeScript, Vite, Tailwind, shadcn/ui | ✅ | |
| Zustand, TanStack Query, Recharts, Lucide | ✅ | |
| Main dashboard | ✅ | |
| Live interview interface, real-time transcript, answer panel | ✅ | |
| Mock interview interface | ✅ | |
| Settings, session history, audio devices, provider configuration | ✅ | |
| Efficient rendering for high-frequency updates | 🟡 | Narrow store selectors, and the level meter draws outside React state. The transcript is capped at 500 lines rather than virtualised |

### Backend (Python + FastAPI)

| Requirement | Status | Notes |
|---|---|---|
| Audio processing | ✅ | VAD and segmentation in Python; capture is in Rust by design |
| Speech recognition, AI integration, question detection | ✅ | |
| Context management, mock engine, sessions, database | ✅ | |
| REST, WebSockets, Tauri commands | ✅ | |
| Sidecar bundled; no Python install needed | ✅ | Verified with the macOS release build; CI builds all three OSes |

### Speech recognition (faster-whisper)

| Requirement | Status | Notes |
|---|---|---|
| Local transcription | ✅ | |
| Automatic language detection; multilingual, not English-only | ✅ | Verified on real English and Spanish speech |
| Configurable model (tiny, base, small, medium, large-v3); default `small` | ✅ | |
| CPU inference | ✅ | int8 |
| Optional GPU acceleration | 🟡 | NVIDIA CUDA path only; not tested on GPU hardware |
| Partial and chunk-based transcription | ✅ | |
| Speaker/source identification; separate mic and system transcripts | ✅ | Labelled by source (you / interviewer); no diarisation within a source |

### AI providers

| Requirement | Status | Notes |
|---|---|---|
| Ollama: local inference, model selection, streaming | ✅ | Tested against fakes |
| Ollama: connection status, model availability, configurable URL | ✅ | |
| OpenAI: Responses API, streaming, model selection | ✅ | Tested against fakes |
| OpenAI: API key, connection test, errors, usage | ✅ | Key kept in the OS keychain |
| Local by default; nothing sent to the cloud without consent | ✅ | Enforced at one check point in the provider manager |
| Clear disclosure of what is sent | ✅ | |
| Don't assume ChatGPT includes API access | ✅ | Explained in the UI and in quota errors |

### Database (SQLite)

| Requirement | Status | Notes |
|---|---|---|
| Settings, sessions, transcripts, answers | ✅ | |
| Mock questions, evaluations, preferences | ✅ | |
| Session summaries | 🟡 | Mock-interview reports only; live sessions get no summary |
| Stored in the OS app-data directory | ✅ | |
| Delete one session; delete all data | ✅ | |

## 3. Cross-platform audio

| Requirement | Status | Notes |
|---|---|---|
| Common interface with separate native implementations | ✅ | |
| Discover devices; select mic and system source | ✅ | |
| Start, stop, pause, resume | ✅ | |
| Levels, chunk streaming, error reporting | ✅ | |
| Disconnect detection and recovery from device changes | ✅ | Automatic reconnect with backoff |
| 16 kHz mono PCM16, configurable chunks, timestamps, source tags | ✅ | |
| Mic and system streams kept separate | ✅ | |
| **Linux:** PipeWire, PulseAudio, pipewire-pulse, mic and monitor capture | ✅ | Native PipeWire is an opt-in build feature; PulseAudio protocol by default; ALSA fallback |
| **Windows:** WASAPI mic and loopback; default or selected devices | 🟡 | Implemented; not run on real hardware |
| **macOS:** CoreAudio mic and ScreenCaptureKit system audio | ✅ | |
| **macOS:** permission, denial, revocation, restart-required | ✅ | |
| Settings page: device, availability, level meter, permission, capture status | ✅ | |
| Mic-only / system-only / both | ✅ | |
| Test-audio buttons | ✅ | |
| Explain unavailable system audio, with troubleshooting | ✅ | |

## 4. Main features

### Mode A: Live interview assistant

| Requirement | Status | Notes |
|---|---|---|
| Workflow: sources, provider, context/resume, Start | ✅ | Requires an "I'm permitted" acknowledgement |
| Local transcription, question detection, contextual answer | ✅ | Question detection tested on 16 phrasings |
| Answer in the floating window; review, copy, dismiss | ✅ | |
| Left panel: session info, source status, indicators, timer | ✅ | |
| Centre panel: transcript, source labels, timestamps, detected questions | ✅ | |
| Right panel: answer, provider, status, copy, regenerate, shorter, more detail | ✅ | Also STAR, Technical and Example styles, and Stop answer |
| Bottom controls: start, pause, resume, stop, session settings | ✅ | |
| Floating window: always on top, resizable, draggable, opacity | ✅ | |
| Floating window: latest answer, copy, hide/show shortcut, closes independently | ✅ | |
| No stealth capture; visible status and stop control | ✅ | |

### Mode B: Mock interview

| Requirement | Status | Notes |
|---|---|---|
| Category, level, duration, difficulty, optional resume | ✅ | |
| AI-generated questions | ✅ | |
| Answer by voice or text; spoken answers transcribed | ✅ | |
| Per-answer evaluation and follow-up questions | ✅ | |
| Final report | ✅ | |
| All 20 categories plus custom topics | ✅ | Also "Resume Deep Dive" |
| Beginner / Intermediate / Advanced / Expert | ✅ | |
| Seven evaluation criteria | ✅ | |
| Score out of 10, strengths, weaknesses, missing points, improved answer, follow-up | ✅ | |
| Report: overall, technical, communication, strongest/weakest topics, study plan | ✅ | Numbers computed in code, not by the model |
| Don't fake unmeasured speaking characteristics | ✅ | Tone, pace and filler words are explicitly not assessed |

## 5. Resume and personal context

| Requirement | Status | Notes |
|---|---|---|
| Upload PDF, DOCX, TXT | ✅ | Pasting text also works |
| Extract information locally | ✅ | Rule-based parser; no model, no network |
| Personalised answers from the resume | ✅ | The most relevant projects and roles are included for each question |
| Explain a project / challenge / technology; prepare experience answers | ✅ | Resume page → Practice |
| Generate questions from the resume | ✅ | |
| Resume-context service | ✅ | `backend/app/resume/` |
| Never sent to the cloud without explicit consent | ✅ | A separate resume consent on top of cloud consent; name and contact details are never sent |
| Edit extracted information | ✅ | Structured profile and raw text |
| Extraction quality on real resumes | 🟡 | Tested on sample resumes only; multi-column PDFs and scanned PDFs are weak or unsupported |

## 6. AI response engine

| Requirement | Status | Notes |
|---|---|---|
| `app/ai/` with base, manager, ollama_provider, openai_provider, prompts, streaming | ✅ | |
| Both providers implement the same interface | ✅ | A test checks the signatures |
| Streaming | ✅ | |
| Configurable temperature where supported | ✅ | Skipped for OpenAI reasoning models |
| Configurable model | ✅ | |
| Request timeout | ✅ | |
| Retry handling | ✅ | Backoff that honours `Retry-After`; never restarts an answer already showing |
| Cancellation | ✅ | Closes the HTTP connection |
| Connection health checks | ✅ | With latency |
| Error messages | ✅ | |
| Token/usage reporting | ✅ | For streamed and JSON calls |
| Conversational, clear, accurate, concise, easy to say aloud | ✅ | In the prompt guidelines |
| Grounded in resume and conversation; no generic answers | ✅ | |
| Never invents personal experience | ✅ | Uses [placeholders] instead |
| Short, Detailed, STAR, Technical, Example styles | ✅ | Plus the concise default |

## 7. Real-time processing

| Requirement | Status | Notes |
|---|---|---|
| Asynchronous pipeline; capture never waits for transcription or AI | ✅ | |
| Non-blocking capture | ✅ | Lock-free ring buffer; non-blocking hand-off |
| Bounded queues | ✅ | Uplink 512, transcription 32 jobs, each UI client 512 events |
| Configurable chunk size | ✅ | |
| Graceful overflow handling | ✅ | Drops the least important work first and reports it |
| Cancel outdated AI requests | ✅ | |
| No duplicate answers for the same question | ✅ | Repeats reuse the existing answer |
| Preserve transcript timestamps | ✅ | |
| Handle partial transcripts | ✅ | |
| No duplicate transcript segments | ✅ | Includes mic-echo suppression |
| Echo suppression tuned on real recordings | 🟡 | Thresholds set from synthetic tests only |
| Separate events: capturing, transcribing, detecting, generating, completed, error | ✅ | Shown in Live and the floating window |

## 8. UI and design

| Requirement | Status | Notes |
|---|---|---|
| Dark-first theme | ✅ | |
| Minimal and professional; clean typography | 🟡 | Applied to the new pages; not visually reviewed |
| Subtle animations (respecting reduced motion) | ✅ | |
| Well-organised panels; consistent spacing; not too many cards | 🟡 | Live setup, Mock and Resume still use their older card layouts |
| Excellent readability | 🟡 | Not visually reviewed |
| Responsive across window sizes | 🟡 | Sidebar collapses to icons; not visually checked at small sizes |
| Avoid gradients, glass effects, oversized elements, distracting motion | ✅ | |
| Navigation: all eight sections in order | ✅ | Grouped as Interview / Prepare / Settings |
| Dashboard: welcome, start live, start mock | ✅ | |
| Dashboard: recent sessions, AI provider, audio device status, local model status | ✅ | |
| Reusable components and a design system | 🟡 | `src/components/ds.tsx` exists, but not every page uses it yet |

## 9. Desktop native features

| Requirement | Status | Notes |
|---|---|---|
| System tray | ✅ | |
| Global keyboard shortcuts | 🟡 | Overlay toggle only |
| Always-on-top window; floating answer window | ✅ | |
| Window transparency where supported | ✅ | |
| Minimise to tray | ❌ | Closing the main window quits the app |
| Start/stop session shortcuts | ❌ | |
| Show/hide overlay shortcut | ✅ | |
| Native notifications | ❌ | |
| Application startup settings (launch at login) | ❌ | |
| Safe shutdown | ✅ | Backend stopped on exit |
| Least-privilege Tauri capabilities | ✅ | Three permissions |
| No arbitrary shell execution exposed | ✅ | |

## 10. Security and privacy

| Requirement | Status | Notes |
|---|---|---|
| Local audio processing, transcription, database and history | ✅ | |
| No automatic cloud upload; no hidden recording | ✅ | |
| API keys in OS credential storage; never hard-coded or logged | ✅ | On Linux this needs a running Secret Service |
| Protected local endpoints; backend bound to localhost | ✅ | 127.0.0.1, random port, per-launch token |
| WebSocket connections validated | ✅ | |
| Appropriate Tauri permissions | ✅ | |
| Explicit cloud consent (user chooses) | ✅ | Timestamped by the server; separate resume consent |
| Delete a session; delete all data | ✅ | |
| Capture status always visible | ✅ | |

## 11. Project structure

| Requirement | Status | Notes |
|---|---|---|
| Maintainable monorepo | ✅ | |
| Suggested layout | 🟡 | Adapted, as the spec allows: the frontend is in `src/`, Tauri in `src-tauri/`. Audio capture is native Rust (`src-tauri/src/audio/`) instead of `backend/app/audio/`, which is the "better separation" the spec invites |
| `shared/api-contracts` | ❌ | TypeScript types mirror the Python models by hand |
| `scripts/`, `docs/`, `.github/workflows/`, README | ✅ | |
| LICENSE | ❌ | No LICENSE file |

## 12. Packaging and distribution

| Requirement | Status | Notes |
|---|---|---|
| Installable without Node, Rust or Python | ✅ | |
| Linux AppImage, .deb, .rpm | 🟡 | Built by CI; installation not tested |
| Windows NSIS and MSI | 🟡 | Built by CI; not installed on real hardware |
| macOS DMG, Apple Silicon | ✅ | |
| macOS Intel build | ❌ | CI runs on an Apple Silicon runner only |
| Code signing and notarisation | ❌ | Builds are unsigned |
| Python backend and runtime bundled | ✅ | About 190 MB sidecar |
| Explain the model download on first launch | 🟡 | Mentioned on the Dashboard, in Audio Settings and in the README; no first-launch prompt |
| Download progress | ❌ | |
| Model selection; models stored in app data | ✅ | |
| No silent large downloads | 🟡 | Sizes are shown, but the download starts on first transcription or "Load now" without a confirmation step |
| First-run setup wizard | ❌ | |

## 13. Development roadmap

| Phase | Status | Notes |
|---|---|---|
| **1. Desktop foundation** | ✅ | Release build starts with no Python installed (backend ready in 0.26 s), clean exit, crash recovery. Verified on macOS; Linux is covered by CI and Docker checks |
| **2. Cross-platform audio** | 🟡 | All features done; Windows not verified on hardware |
| **3. Local speech recognition** | ✅ | Model download "manager" is basic: downloads on first use, no progress UI |
| **4. AI integration** | ✅ | Real Ollama and OpenAI runs still to do |
| **5. Live interview assistant** | ✅ | Only the overlay keyboard shortcut is implemented |
| **6. Mock interview** | ✅ | |
| **7. Desktop polish** | 🟡 | Tray, settings, history, error recovery and installers done. Global shortcuts partial; first-run wizard and updater not done |
| **8. Cross-platform QA** | 🟡 | See below |

Phase 8 detail:

| Test area | Status |
|---|---|
| Linux audio servers | ✅ Real PipeWire and PulseAudio in Docker |
| Linux distributions | 🟡 Ubuntu 22.04 (CI) only |
| Windows 10/11 | ❌ |
| macOS Apple Silicon | ✅ |
| macOS Intel | ❌ |
| Different audio devices | 🟡 Built-in Mac devices and virtual Linux devices |
| Device disconnection | ✅ Automated (synthetic adapter) |
| Permission denial | ✅ macOS |
| Low-memory systems | ❌ |
| Offline mode | 🟡 Local-first by design; not formally tested |
| Backend crash recovery | ✅ |
| Installer and upgrade workflows | ❌ |

## 14. Testing

| Requirement | Status | Notes |
|---|---|---|
| pytest (backend) | ✅ | 117 passed, 1 skipped (the opt-in real-speech test) |
| React Testing Library and Vitest (frontend) | ✅ | 43 passed |
| Rust tests (native) | ✅ | Plus opt-in hardware tests |
| Playwright UI integration tests | ❌ | |
| Tests for device discovery, start/stop, chunk processing | ✅ | |
| Tests for transcription, provider switching, AI streaming | ✅ | |
| Tests for WebSocket events, session persistence | ✅ | |
| Tests for resume parsing, mock scoring | ✅ | |
| GitHub Actions on Linux, Windows and macOS | ✅ | Also real Linux audio-server jobs |
| Tested on the actual target OS | 🟡 | macOS and Linux (Docker) yes; Windows no |

## 15. Performance

| Requirement | Status | Notes |
|---|---|---|
| Responsive UI during capture; no blocking operations | ✅ | |
| Bounded memory | ✅ | Bounded queues and capped histories |
| Efficient transcript rendering | 🟡 | Capped, not virtualised |
| Asynchronous AI requests; obsolete requests cancelled | ✅ | |
| Configurable Whisper model size | ✅ | |
| Graceful when the model exceeds resources | 🟡 | Load errors are reported (with a CUDA hint); no RAM check before loading |
| Measure audio capture latency | ❌ | |
| Measure transcription latency | 🟡 | One measurement: 19 s of speech transcribed in 6.5 s (M-series CPU, `small`, int8); about 1 s from end of speech to transcript |
| Measure AI first-token latency | 🟡 | Recorded and shown for every answer; not benchmarked with a real model |
| Measure memory and CPU | ❌ | |
| Measure audio dropouts | 🟡 | Dropped samples and frames are counted and reported; no study |

## 16. Engineering rules

| Rule | Status | Notes |
|---|---|---|
| 1. No platform audio code in shared logic | ✅ | |
| 2. Never block the capture thread | ✅ | |
| 3. No private data to the cloud without consent | ✅ | |
| 4. No hard-coded API keys | ✅ | |
| 5. Don't assume an audio server or device exists | ✅ | |
| 6. Never fail silently when audio is unavailable | ✅ | |
| 7. No fake transcript data in production | ✅ | Fakes exist only in tests |
| 8. No unbounded audio buffers | ✅ | |
| 9. No unrestricted backend or shell access from the frontend | ✅ | |
| 10. No unnecessary rewrites | ✅ | |
| 11. Typed API contracts | 🟡 | Pydantic on the backend, TypeScript on the frontend, mirrored by hand |
| 12. Tests for each phase | ✅ | |
| 13. Documentation kept current | ✅ | |
| 14. Platform support explicit for platform features | ✅ | Platform table in ARCHITECTURE.md |

## 17–18. Workflow and first task

| Item | Status | Notes |
|---|---|---|
| Architecture, technology choices, audio strategy, sidecar packaging, folder structure, risks, Phase 1 plan | ✅ | `docs/ARCHITECTURE.md` |
| Phase-by-phase implementation with tests and documentation | ✅ | `docs/ROADMAP.md` |
| Report untestable platform features instead of claiming success | ✅ | See the caveats at the top |

---

## Biggest remaining work

1. **Verify on real targets:** Windows 10/11 hardware, an Intel Mac build, and real Ollama and OpenAI runs.
2. **Distribution:** code signing and notarisation, an updater, a first-run wizard, and model download progress with confirmation.
3. **Native polish:** minimise to tray, start/stop session shortcuts, notifications, and launch at login.
4. **UI:** move Live setup, Mock and Resume onto the design system, then do a visual QA pass (dark and light, small windows).
5. **Measurement and QA:** capture latency, memory and CPU, low-memory and offline runs, installer upgrades, and Playwright tests.
