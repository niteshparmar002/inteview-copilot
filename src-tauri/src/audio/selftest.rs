//! "Test audio" button support.
//!
//! * Microphone: record a few seconds through the full pipeline (16 kHz PCM16
//!   chunks), report levels, and play it back so the user hears themselves.
//! * System audio: play a short, quiet test tone and confirm the system
//!   source captures it (Goertzel detection) — proves loopback works end to end.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use cpal::{
    FromSample, SizedSample,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use serde::Serialize;

use super::{
    cpal_backend::map_cpal_error,
    dsp::{SincResampler, compute_levels, i16_to_f32, sine, tone_power_ratio},
    engine::{AudioEngine, record},
    types::{SourceKind, SourceState, TARGET_SAMPLE_RATE},
};
use crate::error::{AppError, AppResult};

pub const TONE_HZ: f32 = 660.0;

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MicTestResult {
    pub duration_ms: u64,
    pub chunks: usize,
    pub sample_rate: u32,
    pub rms_dbfs: f32,
    pub peak_dbfs: f32,
    pub heard_speech: bool,
    pub played_back: bool,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SystemTestResult {
    pub detected: bool,
    pub chunks: usize,
    pub peak_dbfs: f32,
    pub tone_ratio: f32,
    pub message: String,
}

fn require_running(engine: &AudioEngine, kind: SourceKind) -> AppResult<()> {
    let st = engine.status();
    let src = st.sources.iter().find(|s| s.kind == kind);
    match src {
        Some(s) if s.state == SourceState::Running => Ok(()),
        Some(s) => Err(AppError::Audio(format!(
            "The {} isn't capturing ({}).",
            kind.label(),
            s.error
                .clone()
                .unwrap_or_else(|| format!("{:?}", s.state).to_lowercase())
        ))),
        None => Err(AppError::InvalidInput(format!(
            "Start capture with the {} enabled first.",
            kind.label()
        ))),
    }
}

fn flatten(chunks: &[super::types::AudioChunk]) -> Vec<f32> {
    chunks
        .iter()
        .flat_map(|c| c.samples.iter().map(|&s| i16_to_f32(s)))
        .collect()
}

pub fn test_microphone(engine: &AudioEngine, secs: u64) -> AppResult<MicTestResult> {
    require_running(engine, SourceKind::Mic)?;
    let rec = record(engine, &[SourceKind::Mic], Duration::from_secs(secs.clamp(1, 10)));
    let chunks = rec.get(&SourceKind::Mic).cloned().unwrap_or_default();
    let samples = flatten(&chunks);
    let l = compute_levels(&samples);
    let played_back = !samples.is_empty() && play(&samples, TARGET_SAMPLE_RATE).is_ok();
    Ok(MicTestResult {
        duration_ms: samples.len() as u64 * 1000 / TARGET_SAMPLE_RATE as u64,
        chunks: chunks.len(),
        sample_rate: TARGET_SAMPLE_RATE,
        rms_dbfs: l.rms_dbfs,
        peak_dbfs: l.peak_dbfs,
        heard_speech: l.peak_dbfs > -40.0,
        played_back,
    })
}

pub fn test_system_audio(engine: &AudioEngine) -> AppResult<SystemTestResult> {
    require_running(engine, SourceKind::System)?;
    // -24 dBFS: clearly detectable, not startling.
    let tone = sine(TONE_HZ, 48_000, 1.2, 0.063);
    let playing = std::thread::spawn(move || play(&tone, 48_000));
    // Listen past the tone to absorb output + capture buffering on any host.
    let rec = record(engine, &[SourceKind::System], Duration::from_millis(2400));
    let play_result = playing
        .join()
        .unwrap_or_else(|_| Err(AppError::Internal("playback panicked".into())));
    let chunks = rec.get(&SourceKind::System).cloned().unwrap_or_default();
    let samples = flatten(&chunks);
    let l = compute_levels(&samples);
    // Look at the loudest 400 ms window so silence before/after doesn't dilute the ratio.
    let ratio = samples
        .chunks(6400)
        .map(|w| tone_power_ratio(w, TARGET_SAMPLE_RATE, TONE_HZ))
        .fold(0.0f32, f32::max);
    let detected = ratio > 0.3 && l.peak_dbfs > -60.0;
    let message = if let Err(e) = play_result {
        format!("Couldn't play the test tone: {e}")
    } else if detected {
        "System audio is being captured.".into()
    } else if chunks.is_empty() {
        "No system audio arrived. Check permissions and the selected output.".into()
    } else {
        "The test tone wasn't heard. Make sure the selected output is the one playing sound and it isn't muted.".into()
    };
    Ok(SystemTestResult {
        detected,
        chunks: chunks.len(),
        peak_dbfs: l.peak_dbfs,
        tone_ratio: ratio,
        message,
    })
}

/// Play mono samples on the default output device and block until done.
pub fn play(samples: &[f32], rate: u32) -> AppResult<()> {
    let samples = samples.to_vec();
    std::thread::spawn(move || -> AppResult<()> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| AppError::Audio("No output device".into()))?;
        let supported = device.default_output_config().map_err(map_cpal_error)?;
        let config: cpal::StreamConfig = supported.config();
        // Ask for ~20 ms buffers (PulseAudio defaults to ~2 s); fall back to the
        // host default if the device refuses.
        let low_latency = match *supported.buffer_size() {
            cpal::SupportedBufferSize::Range { min, max } => Some(cpal::BufferSize::Fixed(
                (config.sample_rate * super::cpal_backend::LOW_LATENCY_MS / 1000).clamp(min, max),
            )),
            cpal::SupportedBufferSize::Unknown => None,
        };
        let mut out = Vec::new();
        let mut rs = SincResampler::new(rate, config.sample_rate);
        rs.process(&samples, &mut out);
        rs.process(&vec![0.0; rate as usize / 10], &mut out); // flush filter tail
        let data = Arc::new(out);
        let pos = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(AtomicBool::new(false));
        let build = |cfg: &cpal::StreamConfig| match supported.sample_format() {
            cpal::SampleFormat::F32 => build_out::<f32>(&device, cfg, data.clone(), pos.clone(), done.clone()),
            cpal::SampleFormat::I16 => build_out::<i16>(&device, cfg, data.clone(), pos.clone(), done.clone()),
            cpal::SampleFormat::I32 => build_out::<i32>(&device, cfg, data.clone(), pos.clone(), done.clone()),
            cpal::SampleFormat::U16 => build_out::<u16>(&device, cfg, data.clone(), pos.clone(), done.clone()),
            other => Err(AppError::Audio(format!("unsupported output format {other}"))),
        };
        let stream = match low_latency {
            Some(bs) => {
                let fixed = cpal::StreamConfig {
                    buffer_size: bs,
                    ..config
                };
                build(&fixed).or_else(|_| build(&config))
            }
            None => build(&config),
        }?;
        stream.play().map_err(map_cpal_error)?;
        let max = Duration::from_millis(data.len() as u64 * 1000 / config.sample_rate as u64 + 1500);
        let start = std::time::Instant::now();
        while !done.load(Ordering::Relaxed) && start.elapsed() < max {
            std::thread::sleep(Duration::from_millis(20));
        }
        std::thread::sleep(Duration::from_millis(100));
        Ok(())
    })
    .join()
    .map_err(|_| AppError::Internal("playback thread panicked".into()))?
}

fn build_out<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    data: Arc<Vec<f32>>,
    pos: Arc<AtomicUsize>,
    done: Arc<AtomicBool>,
) -> AppResult<cpal::Stream>
where
    T: SizedSample + FromSample<f32> + Send + 'static,
{
    let channels = config.channels.max(1) as usize;
    device
        .build_output_stream::<T, _, _>(
            *config,
            move |out: &mut [T], _| {
                let mut p = pos.load(Ordering::Relaxed);
                for frame in out.chunks_mut(channels) {
                    let v = data.get(p).copied().unwrap_or(0.0);
                    p += 1;
                    for s in frame {
                        *s = T::from_sample(v);
                    }
                }
                pos.store(p, Ordering::Relaxed);
                if p >= data.len() {
                    done.store(true, Ordering::Relaxed);
                }
            },
            |e| tracing::warn!(error = %e, "playback error"),
            None,
        )
        .map_err(map_cpal_error)
}
