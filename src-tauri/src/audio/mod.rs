//! Cross-platform audio subsystem.
//!
//! * `types`        — platform-independent data model (16 kHz mono PCM16 chunks).
//! * `backend`      — the adapter interface every OS implements.
//! * `platform/*`   — native adapters: macOS (CoreAudio + ScreenCaptureKit),
//!   Windows (WASAPI + loopback), Linux (PipeWire → PulseAudio → ALSA).
//! * `cpal_backend` — shared cpal plumbing used by the adapters.
//! * `engine`       — per-source workers: resample, chunk, timestamp, recover.
//! * `dsp`          — pure signal processing.
//! * `selftest`     — the "Test audio" feature.
//! * `uplink`       — streams chunks to the local backend for transcription.

pub mod backend;
pub mod cpal_backend;
pub mod dsp;
pub mod engine;
pub mod platform;
pub mod selftest;
pub mod types;
pub mod uplink;
