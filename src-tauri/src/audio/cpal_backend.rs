//! Shared cpal plumbing used by every platform adapter:
//! microphones everywhere, WASAPI loopback (Windows), PipeWire sink capture /
//! PulseAudio monitor sources (Linux), CoreAudio microphones (macOS).

use cpal::{
    FromSample, SampleFormat, SizedSample,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};

use super::{
    backend::{FaultSink, LocalStream, OpenedStream, OwnedStream, SampleSink, StreamFault, StreamMeta},
    dsp::frame_to_mono,
    types::{DeviceInfo, SourceKind},
};
use crate::error::{AppError, AppResult};

pub fn map_cpal_error(e: cpal::Error) -> AppError {
    use cpal::ErrorKind::*;
    match e.kind() {
        PermissionDenied => AppError::Permission(format!("{e}")),
        DeviceBusy => AppError::Audio(format!("{e} — the device is in use by another application.")),
        DeviceNotAvailable => AppError::Audio(format!("{e} — the device was disconnected.")),
        UnsupportedConfig => AppError::Audio(format!("{e} — the device does not support the requested format.")),
        _ => AppError::Audio(e.to_string()),
    }
}

pub fn device_name(d: &cpal::Device) -> String {
    d.description()
        .map(|desc| desc.name().to_string())
        .or_else(|_| d.id().map(|i| i.to_string()))
        .unwrap_or_else(|_| "Unknown device".into())
}

pub fn device_id(d: &cpal::Device) -> Option<String> {
    d.id().ok().map(|i| i.to_string())
}

/// Find a device by its persisted id string.
pub fn find_device(host: &cpal::Host, id: &str) -> Option<cpal::Device> {
    let parsed = id.parse::<cpal::DeviceId>().ok()?;
    host.device_by_id(&parsed)
}

/// Enumerate devices, letting the platform decide which ones are
/// microphones and which can capture system output.
pub fn enumerate(
    host: &cpal::Host,
    classify: impl Fn(&cpal::Device, &str, &str) -> Option<(SourceKind, String)>,
    default_mic: Option<String>,
    default_system: Option<String>,
) -> AppResult<Vec<DeviceInfo>> {
    let mut out = Vec::new();
    for d in host.devices().map_err(map_cpal_error)? {
        let Some(id) = device_id(&d) else { continue };
        let name = device_name(&d);
        if let Some((kind, backend)) = classify(&d, &id, &name) {
            let default = match kind {
                SourceKind::Mic => default_mic.as_deref(),
                SourceKind::System => default_system.as_deref(),
            };
            out.push(DeviceInfo {
                is_default: default == Some(id.as_str()),
                id,
                name,
                kind,
                backend,
            });
        }
    }
    out.sort_by(|a, b| {
        (a.kind as u8, !a.is_default, a.name.to_lowercase()).cmp(&(b.kind as u8, !b.is_default, b.name.to_lowercase()))
    });
    out.dedup_by(|a, b| a.id == b.id);
    Ok(out)
}

struct CpalLocal(cpal::Stream);

impl LocalStream for CpalLocal {
    fn pause(&mut self) -> AppResult<()> {
        self.0.pause().map_err(map_cpal_error)
    }
    fn resume(&mut self) -> AppResult<()> {
        self.0.play().map_err(map_cpal_error)
    }
}

/// Open `device` as a capture stream. For an *output* device the host
/// performs loopback (WASAPI loopback, PipeWire `stream.capture.sink`,
/// CoreAudio process tap).
/// Callback period requested when `low_latency` is set (PulseAudio otherwise
/// uses its ~2 s default record fragment).
pub const LOW_LATENCY_MS: u32 = 20;

pub fn open_capture(
    resolve: impl FnOnce() -> AppResult<cpal::Device> + Send + 'static,
    loopback: bool,
    low_latency: bool,
    backend: String,
    sink: SampleSink,
    fault: FaultSink,
) -> AppResult<OpenedStream> {
    OwnedStream::spawn(if loopback { "loopback" } else { "input" }, move || {
        let device = resolve()?;
        let supported = if loopback {
            device.default_output_config()
        } else {
            device.default_input_config()
        }
        .map_err(map_cpal_error)?;
        let format = supported.sample_format();
        let mut config: cpal::StreamConfig = supported.config();
        if low_latency && let cpal::SupportedBufferSize::Range { min, max } = *supported.buffer_size() {
            let frames = (config.sample_rate * LOW_LATENCY_MS / 1000).clamp(min, max);
            config.buffer_size = cpal::BufferSize::Fixed(frames);
        }
        let stream = match format {
            SampleFormat::F32 => build::<f32>(&device, &config, sink, fault),
            SampleFormat::I16 => build::<i16>(&device, &config, sink, fault),
            SampleFormat::I32 => build::<i32>(&device, &config, sink, fault),
            SampleFormat::U16 => build::<u16>(&device, &config, sink, fault),
            SampleFormat::I8 => build::<i8>(&device, &config, sink, fault),
            SampleFormat::U8 => build::<u8>(&device, &config, sink, fault),
            SampleFormat::F64 => build::<f64>(&device, &config, sink, fault),
            other => {
                return Err(AppError::Audio(format!("Unsupported sample format '{other}'")));
            }
        }?;
        stream.play().map_err(map_cpal_error)?;
        let meta = StreamMeta {
            device_id: device_id(&device),
            device_name: device_name(&device),
            backend,
            sample_rate: config.sample_rate,
            channels: config.channels,
        };
        Ok((Box::new(CpalLocal(stream)) as Box<dyn LocalStream>, meta))
    })
}

fn build<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    mut sink: SampleSink,
    fault: FaultSink,
) -> AppResult<cpal::Stream>
where
    T: SizedSample + Send + 'static,
    f32: FromSample<T>,
{
    let channels = config.channels.max(1) as usize;
    let mut mono: Vec<f32> = Vec::with_capacity(8192);
    device
        .build_input_stream::<T, _, _>(
            *config,
            move |data: &[T], _: &cpal::InputCallbackInfo| {
                // Real-time context: reuse the buffer; no locks or logging.
                mono.clear();
                mono.extend(data.chunks_exact(channels).map(frame_to_mono));
                sink(&mono);
            },
            move |err: cpal::Error| {
                use cpal::ErrorKind::*;
                let f = match err.kind() {
                    Xrun | RealtimeDenied => return,
                    PermissionDenied => StreamFault::PermissionDenied(err.to_string()),
                    DeviceNotAvailable | StreamInvalidated | DeviceChanged => {
                        StreamFault::Disconnected(err.to_string())
                    }
                    _ => StreamFault::Other(err.to_string()),
                };
                fault(f);
            },
            None,
        )
        .map_err(map_cpal_error)
}

/// Shared helper: resolve an id or fall back to the host default.
pub fn resolve_or_default(
    host: &cpal::Host,
    id: Option<&str>,
    default: impl FnOnce(&cpal::Host) -> Option<cpal::Device>,
    what: &str,
) -> AppResult<cpal::Device> {
    match id {
        Some(id) => find_device(host, id).ok_or_else(|| AppError::Audio(format!("{what} '{id}' is not available"))),
        None => default(host).ok_or_else(|| AppError::Audio(format!("No {what} found"))),
    }
}
