//! macOS adapter.
//!
//! * Microphone: CoreAudio (via cpal). Permission: AVFoundation.
//! * System audio: **ScreenCaptureKit** (macOS 13+). Permission: "Screen &
//!   System Audio Recording" (CoreGraphics preflight/request). macOS only
//!   applies a newly granted screen-recording permission after the app
//!   restarts, which we report as `restart_required`.

use std::{
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use cpal::traits::HostTrait;
use objc2_av_foundation::{AVAuthorizationStatus, AVCaptureDevice, AVMediaTypeAudio};
use screencapturekit::prelude::*;

use crate::audio::{
    backend::{AudioBackend, FaultSink, LocalStream, OpenedStream, OwnedStream, SampleSink, StreamFault, StreamMeta},
    cpal_backend::{device_id, enumerate, open_capture, resolve_or_default},
    types::{DeviceInfo, PermissionReport, PermissionState, SourceKind, SystemAudioSupport},
};
use crate::error::{AppError, AppResult};

pub const SCK_DEVICE_ID: &str = "screencapturekit:system";
const SCK_RATE: u32 = 48_000;
const SCK_CHANNELS: u16 = 2;

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGPreflightScreenCaptureAccess() -> bool;
    fn CGRequestScreenCaptureAccess() -> bool;
}

/// Set once we've shown the screen-recording prompt in this process.
static SCREEN_REQUESTED: AtomicBool = AtomicBool::new(false);

fn macos_version() -> (u32, u32) {
    static V: OnceLock<(u32, u32)> = OnceLock::new();
    *V.get_or_init(|| {
        let out = std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", "kern.osproductversion"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .unwrap_or_default();
        let mut it = out.trim().split('.').map(|p| p.parse::<u32>().unwrap_or(0));
        (it.next().unwrap_or(0), it.next().unwrap_or(0))
    })
}

fn sck_supported() -> bool {
    macos_version() >= (13, 0)
}

fn mic_permission() -> PermissionState {
    let Some(media) = (unsafe { AVMediaTypeAudio }) else {
        return PermissionState::Unknown;
    };
    let status = unsafe { AVCaptureDevice::authorizationStatusForMediaType(media) };
    match status {
        AVAuthorizationStatus::Authorized => PermissionState::Granted,
        AVAuthorizationStatus::Denied => PermissionState::Denied,
        AVAuthorizationStatus::Restricted => PermissionState::Restricted,
        AVAuthorizationStatus::NotDetermined => PermissionState::NotDetermined,
        _ => PermissionState::Unknown,
    }
}

fn screen_permission() -> PermissionState {
    if unsafe { CGPreflightScreenCaptureAccess() } {
        PermissionState::Granted
    } else if SCREEN_REQUESTED.load(Ordering::Relaxed) {
        PermissionState::Denied
    } else {
        // macOS can't distinguish "never asked" from "denied" without prompting.
        PermissionState::NotDetermined
    }
}

pub struct MacBackend;

impl MacBackend {
    pub fn new() -> Self {
        Self
    }
}

impl AudioBackend for MacBackend {
    fn host_name(&self) -> String {
        "CoreAudio + ScreenCaptureKit".into()
    }

    fn list_devices(&self) -> AppResult<Vec<DeviceInfo>> {
        let host = cpal::default_host();
        let default_mic = self.default_device_id(SourceKind::Mic);
        let mut devices = enumerate(
            &host,
            |d, _, _| {
                use cpal::traits::DeviceTrait;
                d.supports_input().then(|| (SourceKind::Mic, "CoreAudio".into()))
            },
            default_mic,
            None,
        )?;
        if sck_supported() {
            // ScreenCaptureKit records the mixed system output, not a specific device.
            devices.push(DeviceInfo {
                id: SCK_DEVICE_ID.into(),
                name: "All system audio".into(),
                kind: SourceKind::System,
                is_default: true,
                backend: "ScreenCaptureKit".into(),
            });
        }
        Ok(devices)
    }

    fn default_device_id(&self, kind: SourceKind) -> Option<String> {
        match kind {
            SourceKind::Mic => cpal::default_host().default_input_device().as_ref().and_then(device_id),
            SourceKind::System => sck_supported().then(|| SCK_DEVICE_ID.to_string()),
        }
    }

    fn system_audio_support(&self) -> SystemAudioSupport {
        let (major, minor) = macos_version();
        let mut troubleshooting = vec![
            "Open System Settings → Privacy & Security → Screen & System Audio Recording and enable Interview Copilot.".into(),
            "After enabling it, quit and reopen Interview Copilot — macOS applies this permission only on restart.".into(),
            "When running a development build from a terminal, macOS attributes the permission to the terminal app instead.".into(),
            "If capture still fails, toggle the permission off and on again, then restart the app.".into(),
        ];
        if !sck_supported() {
            troubleshooting.insert(0, "Update to macOS 13 Ventura or later.".into());
            return SystemAudioSupport {
                available: false,
                backend: None,
                reason: Some(format!(
                    "System-audio capture needs ScreenCaptureKit audio (macOS 13 or later); this Mac runs macOS {major}.{minor}."
                )),
                troubleshooting,
            };
        }
        let granted = screen_permission() == PermissionState::Granted;
        SystemAudioSupport {
            available: granted,
            backend: Some("ScreenCaptureKit".into()),
            reason: (!granted).then(|| {
                "macOS requires the Screen & System Audio Recording permission before any app can capture system audio. \
                 Interview Copilot records audio only; no screen images are stored."
                    .into()
            }),
            troubleshooting,
        }
    }

    fn permissions(&self) -> PermissionReport {
        let system = if sck_supported() {
            screen_permission()
        } else {
            PermissionState::Unknown
        };
        PermissionReport {
            microphone: mic_permission(),
            system_audio: system,
            restart_required: SCREEN_REQUESTED.load(Ordering::Relaxed) && system != PermissionState::Granted,
        }
    }

    fn request_permission(&self, kind: SourceKind) -> PermissionState {
        match kind {
            SourceKind::Mic => {
                if mic_permission() == PermissionState::NotDetermined
                    && let Some(media) = unsafe { AVMediaTypeAudio }
                {
                    let (tx, rx) = std::sync::mpsc::channel();
                    let block = block2::RcBlock::new(move |_granted: objc2::runtime::Bool| {
                        let _ = tx.send(());
                    });
                    unsafe { AVCaptureDevice::requestAccessForMediaType_completionHandler(media, &block) };
                    // The prompt is asynchronous; wait briefly so we can return a fresh state.
                    let _ = rx.recv_timeout(Duration::from_secs(60));
                }
                mic_permission()
            }
            SourceKind::System => {
                SCREEN_REQUESTED.store(true, Ordering::Relaxed);
                unsafe { CGRequestScreenCaptureAccess() };
                screen_permission()
            }
        }
    }

    fn privacy_settings_url(&self, kind: SourceKind) -> Option<&'static str> {
        Some(match kind {
            SourceKind::Mic => "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
            SourceKind::System => "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
        })
    }

    fn open(&self, kind: SourceKind, id: Option<&str>, sink: SampleSink, fault: FaultSink) -> AppResult<OpenedStream> {
        match kind {
            SourceKind::Mic => {
                if mic_permission() == PermissionState::Denied {
                    return Err(AppError::Permission(
                        "Microphone access is turned off for Interview Copilot in System Settings.".into(),
                    ));
                }
                let id = id.map(str::to_owned);
                open_capture(
                    move || {
                        resolve_or_default(
                            &cpal::default_host(),
                            id.as_deref(),
                            |h| h.default_input_device(),
                            "microphone",
                        )
                    },
                    false,
                    false,
                    "CoreAudio".into(),
                    sink,
                    fault,
                )
            }
            SourceKind::System => {
                if !sck_supported() {
                    return Err(AppError::Audio("System audio requires macOS 13 or later.".into()));
                }
                if screen_permission() != PermissionState::Granted {
                    return Err(AppError::Permission(
                        "Screen & System Audio Recording permission is required to capture system audio.".into(),
                    ));
                }
                open_sck(sink, fault)
            }
        }
    }
}

// ── ScreenCaptureKit stream ─────────────────────────────────────────────────

struct AudioOut {
    sink: Mutex<SampleSink>,
    paused: Arc<AtomicBool>,
    scratch: Mutex<(Vec<f32>, Vec<f32>)>,
}

impl SCStreamOutputTrait for AudioOut {
    fn did_output_sample_buffer(&self, sample: CMSampleBuffer, ty: SCStreamOutputType) {
        if !matches!(ty, SCStreamOutputType::Audio) || self.paused.load(Ordering::Relaxed) {
            return;
        }
        let Ok(list) = sample.audio_buffer_list() else {
            return;
        };
        let is_float = sample.format_description().map(|f| f.audio_is_float()).unwrap_or(true);
        let Ok(mut guard) = self.scratch.lock() else {
            return;
        };
        let (mono, plane) = &mut *guard;
        mono.clear();
        let mut planes = 0usize;
        for buf in &list {
            plane.clear();
            decode(buf.data(), is_float, plane);
            let ch = buf.number_channels.max(1) as usize;
            let frames = plane.len() / ch;
            if mono.len() < frames {
                mono.resize(frames, 0.0);
            }
            for (i, frame) in plane.chunks_exact(ch).enumerate() {
                mono[i] += frame.iter().sum::<f32>() / ch as f32;
            }
            planes += 1;
        }
        if planes > 1 {
            // Non-interleaved: one buffer per channel → average across planes.
            let inv = 1.0 / planes as f32;
            mono.iter_mut().for_each(|s| *s *= inv);
        }
        if let Ok(mut sink) = self.sink.lock() {
            sink(mono);
        }
    }
}

fn decode(bytes: &[u8], is_float: bool, out: &mut Vec<f32>) {
    if is_float {
        out.extend(
            bytes
                .chunks_exact(4)
                .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]])),
        );
    } else {
        out.extend(
            bytes
                .chunks_exact(2)
                .map(|b| i16::from_ne_bytes([b[0], b[1]]) as f32 / i16::MAX as f32),
        );
    }
}

/// SCK delivers video even when we only want audio; ignore it cheaply.
struct NoVideo;
impl SCStreamOutputTrait for NoVideo {
    fn did_output_sample_buffer(&self, _: CMSampleBuffer, _: SCStreamOutputType) {}
}

struct Delegate {
    fault: FaultSink,
}

impl SCStreamDelegateTrait for Delegate {
    fn did_stop_with_error(&self, error: SCError) {
        let msg = error.to_string();
        let lower = msg.to_lowercase();
        (self.fault)(
            if lower.contains("permission") || lower.contains("declined") || lower.contains("not authorized") {
                StreamFault::PermissionDenied(format!("macOS stopped system-audio capture: {msg}"))
            } else {
                StreamFault::Disconnected(format!("System-audio capture stopped: {msg}"))
            },
        );
    }
}

struct SckLocal {
    stream: SCStream,
    paused: Arc<AtomicBool>,
}

impl LocalStream for SckLocal {
    // Pausing gates samples; the SCK session stays up so resume is instant.
    fn pause(&mut self) -> AppResult<()> {
        self.paused.store(true, Ordering::Relaxed);
        Ok(())
    }
    fn resume(&mut self) -> AppResult<()> {
        self.paused.store(false, Ordering::Relaxed);
        Ok(())
    }
}

impl Drop for SckLocal {
    fn drop(&mut self) {
        let _ = self.stream.stop_capture();
    }
}

fn sck_err(context: &str, e: impl std::fmt::Display) -> AppError {
    AppError::Audio(format!("{context}: {e}"))
}

fn open_sck(sink: SampleSink, fault: FaultSink) -> AppResult<OpenedStream> {
    OwnedStream::spawn("sck", move || {
        let content = SCShareableContent::get().map_err(|e| {
            AppError::Permission(format!(
                "macOS refused access to system audio ({e}). Check Screen & System Audio Recording."
            ))
        })?;
        let display = content
            .displays()
            .into_iter()
            .next()
            .ok_or_else(|| AppError::Audio("No display available for ScreenCaptureKit".into()))?;
        let filter = SCContentFilter::create()
            .with_display(&display)
            .with_excluding_windows(&[])
            .build()
            .map_err(|e| sck_err("content filter", e))?;
        let config = SCStreamConfiguration::new()
            .with_width(2)
            .with_height(2)
            .with_minimum_frame_interval(&CMTime::new(1, 1))
            .with_captures_audio(true)
            .with_sample_rate(SCK_RATE as i32)
            .with_channel_count(SCK_CHANNELS as i32)
            .with_excludes_current_process_audio(false);
        let paused = Arc::new(AtomicBool::new(false));
        let mut stream = SCStream::new_with_delegate(&filter, &config, Delegate { fault })
            .map_err(|e| sck_err("create stream", e))?;
        stream
            .add_output_handler(
                AudioOut {
                    sink: Mutex::new(sink),
                    paused: paused.clone(),
                    scratch: Mutex::new((Vec::new(), Vec::new())),
                },
                SCStreamOutputType::Audio,
            )
            .map_err(|e| sck_err("audio output", e))?;
        stream
            .add_output_handler(NoVideo, SCStreamOutputType::Screen)
            .map_err(|e| sck_err("video output", e))?;
        stream.start_capture().map_err(|e| {
            let msg = e.to_string();
            if msg.to_lowercase().contains("declined") || msg.to_lowercase().contains("permission") {
                AppError::Permission(format!("macOS declined system-audio capture: {msg}"))
            } else {
                sck_err("start capture", msg)
            }
        })?;
        let meta = StreamMeta {
            device_id: Some(SCK_DEVICE_ID.into()),
            device_name: "All system audio".into(),
            backend: "ScreenCaptureKit".into(),
            sample_rate: SCK_RATE,
            channels: SCK_CHANNELS,
        };
        Ok((Box::new(SckLocal { stream, paused }) as Box<dyn LocalStream>, meta))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_float_and_int_pcm() {
        let mut out = Vec::new();
        let bytes: Vec<u8> = [0.5f32, -0.25].iter().flat_map(|f| f.to_ne_bytes()).collect();
        decode(&bytes, true, &mut out);
        assert_eq!(out, vec![0.5, -0.25]);
        out.clear();
        let bytes: Vec<u8> = [i16::MAX, 0].iter().flat_map(|i| i.to_ne_bytes()).collect();
        decode(&bytes, false, &mut out);
        assert_eq!(out, vec![1.0, 0.0]);
    }

    #[test]
    fn version_is_parsed() {
        assert!(macos_version().0 >= 11);
    }
}
