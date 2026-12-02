# Interview Copilot

Cross-platform desktop (Linux · Windows · macOS) real-time AI interview
assistant and mock-interview coach.

Tauri 2 (Rust) shell · React + TypeScript + Vite + shadcn/ui · Python FastAPI
sidecar · SQLite · faster-whisper · Ollama / OpenAI.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/ROADMAP.md](docs/ROADMAP.md) and [docs/SPEC_STATUS.md](docs/SPEC_STATUS.md) (what is done against the full specification).

## Prerequisites

- Node 20+, Rust (stable), Python 3.11+ (developers only — end users don't need Python)
- **Linux:** `sudo apt install libwebkit2gtk-4.1-dev libappindicator3-dev librsvg2-dev patchelf libasound2-dev libssl-dev clang libclang-dev`
  (plus `libpipewire-0.3-dev libspa-0.2-dev` for `--features native-pipewire`)
- **Windows:** WebView2 (preinstalled on Windows 10/11) and MSVC build tools
- **macOS 13+:** Xcode Command Line Tools (the ScreenCaptureKit bridge is built with Swift)

## Develop

```bash
npm install
npm run backend:setup      # create backend/.venv and install Python deps
npm run tauri dev          # run the desktop app (dev uses the venv backend)
npm run check              # typecheck + vitest + pytest + cargo fmt/clippy/test
IC_REAL_STT=<dir of 16 kHz wavs> backend/.venv/bin/pytest backend/tests/test_real_stt.py -s   # real faster-whisper
cd src-tauri && cargo test --lib -- --ignored hardware --nocapture    # real-device audio tests
scripts/linux-check.sh                     # Linux clippy + tests in Docker (both builds)
scripts/linux-audio-e2e.sh pipewire        # real PipeWire/PulseAudio servers in Docker
IC_CROSS_CHECK=1 cargo clippy --target x86_64-pc-windows-msvc   # type-check Windows from any host
npm run tauri build        # freezes the backend (PyInstaller) + builds installers
```

Logs: set `INTERVIEW_COPILOT_LOG=debug` (uses `tracing` env-filter syntax).

## Using it

1. **AI Providers.** Choose Ollama (local; install it from ollama.com and `ollama pull` a model) or OpenAI (API key, model, cloud consent). Use *Test connection* to check it works.
2. **Audio Settings.** Pick your mic and system-audio source, run the tests, and choose a speech model.
3. **Resume.** Upload your resume (PDF, DOCX or TXT) to an interview context. It's read and structured on this computer. Check and correct the extracted roles, projects and skills, then use *Practice* to prepare answers and see likely questions.
4. **Live Interview.** Pick a context (resume and job description), confirm you're permitted, and click Start. Answers appear in the dashboard and in the floating window (⌘/Ctrl+Shift+Space).
5. **Mock Interview.** Pick a category (*Resume Deep Dive* asks about your own projects), level and duration, answer by typing or speaking, and get scored feedback and a study plan.

The first transcription downloads the Whisper model (`small` is about 480 MB).

## Data & privacy

- Settings, sessions and transcripts are stored in SQLite in the OS app-data
  directory. You can delete one session or all of them from the app.
- API keys are stored in the OS keychain only.
- Out of the box, transcription is local and the default AI is Ollama on
  localhost. No interview content goes to a cloud provider until you give
  explicit consent in General Settings → Privacy.
- Your resume needs a **second, separate** consent before it goes to a cloud
  provider. Even then, your name and contact details are never sent. Without
  it, cloud answers are written without your resume.
