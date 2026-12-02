//! Linux adapter. Picks the best available audio server at runtime:
//!
//! 1. **PipeWire, native** (`native-pipewire` feature) — mics are sources;
//!    system audio is captured from sinks via `stream.capture.sink`.
//! 2. **PulseAudio protocol** — real PulseAudio *or* PipeWire through
//!    pipewire-pulse (the default build; no native library needed). System
//!    audio comes from `*.monitor` sources.
//! 3. **ALSA** — microphones only; system audio unavailable (explained in UI).

use cpal::{
    HostId,
    traits::{DeviceTrait, HostTrait},
};

use crate::audio::{
    backend::{AudioBackend, FaultSink, OpenedStream, SampleSink},
    cpal_backend::{device_id, enumerate, open_capture, resolve_or_default},
    types::{DeviceInfo, PermissionReport, PermissionState, SourceKind, SystemAudioSupport},
};
use crate::error::{AppError, AppResult};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Server {
    // Only constructed with the `native-pipewire` feature.
    #[cfg_attr(not(feature = "native-pipewire"), allow(dead_code))]
    PipeWire,
    PulseAudio,
    Alsa,
}

pub struct LinuxBackend {
    server: Server,
}

fn is_monitor(id: &str, name: &str) -> bool {
    id.ends_with(".monitor") || name.starts_with("Monitor of ")
}

/// cpal's PipeWire host exposes `input_default` / `output_default` /
/// `sink_default` pseudo-devices that track the default. The UI already has a
/// "Default" choice (which opens these), so they're hidden from the list.
fn is_pipewire_pseudo_default(id: &str) -> bool {
    id.starts_with("pipewire:") && id.ends_with("_default")
}

fn host_id(server: Server) -> HostId {
    match server {
        #[cfg(feature = "native-pipewire")]
        Server::PipeWire => HostId::PipeWire,
        #[cfg(not(feature = "native-pipewire"))]
        Server::PipeWire => unreachable!("native PipeWire support is not compiled in"),
        Server::PulseAudio => HostId::PulseAudio,
        Server::Alsa => HostId::Alsa,
    }
}

fn open_host(server: Server) -> AppResult<cpal::Host> {
    cpal::host_from_id(host_id(server)).map_err(|e| AppError::Audio(format!("audio server unavailable: {e}")))
}

impl LinuxBackend {
    pub fn new() -> Self {
        let available = cpal::available_hosts();
        let usable = |s: Server| available.contains(&host_id(s)) && cpal::host_from_id(host_id(s)).is_ok();
        let mut server = Server::Alsa;
        #[cfg(feature = "native-pipewire")]
        if usable(Server::PipeWire) {
            server = Server::PipeWire;
        }
        // The PulseAudio protocol also reaches PipeWire through pipewire-pulse.
        if server == Server::Alsa && usable(Server::PulseAudio) {
            server = Server::PulseAudio;
        }
        tracing::info!(?server, "linux audio server selected");
        Self { server }
    }

    fn host(&self) -> AppResult<cpal::Host> {
        open_host(self.server)
    }
}

impl AudioBackend for LinuxBackend {
    fn host_name(&self) -> String {
        match self.server {
            Server::PipeWire => "PipeWire",
            Server::PulseAudio => "PulseAudio",
            Server::Alsa => "ALSA",
        }
        .into()
    }

    fn list_devices(&self) -> AppResult<Vec<DeviceInfo>> {
        let host = self.host()?;
        let server = self.server;
        enumerate(
            &host,
            move |d, id, name| match server {
                Server::PipeWire => {
                    // cpal maps PipeWire nodes as: Audio/Sink → duplex (playback +
                    // capturable monitor), Audio/Source → input, app playback
                    // streams → output-only (skipped).
                    match (d.supports_input(), d.supports_output()) {
                        _ if is_pipewire_pseudo_default(id) => None,
                        (true, true) => Some((SourceKind::System, "PipeWire (output monitor)".into())),
                        (true, false) => Some((SourceKind::Mic, "PipeWire".into())),
                        _ => None,
                    }
                }
                Server::PulseAudio => {
                    if is_monitor(id, name) {
                        Some((SourceKind::System, "PulseAudio monitor".into()))
                    } else if d.supports_input() {
                        Some((SourceKind::Mic, "PulseAudio".into()))
                    } else {
                        None
                    }
                }
                Server::Alsa => (d.supports_input() && !is_monitor(id, name)).then(|| (SourceKind::Mic, "ALSA".into())),
            },
            self.default_device_id(SourceKind::Mic),
            self.default_device_id(SourceKind::System),
        )
    }

    fn default_device_id(&self, kind: SourceKind) -> Option<String> {
        let host = self.host().ok()?;
        match (kind, self.server) {
            (SourceKind::Mic, _) => host.default_input_device().as_ref().and_then(device_id),
            (SourceKind::System, Server::PipeWire) => host.default_output_device().as_ref().and_then(device_id),
            // The monitor of the default sink.
            (SourceKind::System, Server::PulseAudio) => host
                .default_output_device()
                .as_ref()
                .and_then(device_id)
                .map(|id| format!("{id}.monitor")),
            (SourceKind::System, Server::Alsa) => None,
        }
    }

    fn system_audio_support(&self) -> SystemAudioSupport {
        let mut troubleshooting = vec![
            "Check the audio server: `pactl info` should print \"Server Name\" (PipeWire or PulseAudio).".into(),
            "Pick the output/monitor that your call app plays through (headphones vs speakers).".into(),
            "Sandboxed installs (Flatpak/Snap) need the PulseAudio/PipeWire socket permission.".into(),
        ];
        match self.server {
            Server::PipeWire => SystemAudioSupport {
                available: true,
                backend: Some("PipeWire".into()),
                reason: None,
                troubleshooting,
            },
            Server::PulseAudio => SystemAudioSupport {
                available: true,
                backend: Some("PulseAudio monitor sources".into()),
                reason: None,
                troubleshooting,
            },
            Server::Alsa => {
                troubleshooting.insert(
                    0,
                    "Install and start PipeWire (with pipewire-pulse) or PulseAudio, then restart Interview Copilot."
                        .into(),
                );
                SystemAudioSupport {
                    available: false,
                    backend: None,
                    reason: Some(
                        "No PipeWire or PulseAudio server is running. Plain ALSA cannot record what other apps play."
                            .into(),
                    ),
                    troubleshooting,
                }
            }
        }
    }

    fn permissions(&self) -> PermissionReport {
        PermissionReport {
            microphone: PermissionState::NotRequired,
            system_audio: if self.server == Server::Alsa {
                PermissionState::Unknown
            } else {
                PermissionState::NotRequired
            },
            restart_required: false,
        }
    }

    fn request_permission(&self, _kind: SourceKind) -> PermissionState {
        PermissionState::NotRequired
    }

    fn privacy_settings_url(&self, _kind: SourceKind) -> Option<&'static str> {
        None
    }

    fn open(&self, kind: SourceKind, id: Option<&str>, sink: SampleSink, fault: FaultSink) -> AppResult<OpenedStream> {
        let server = self.server;
        let backend = self.host_name();
        let id = id.map(str::to_owned).or_else(|| self.default_device_id(kind));
        let reopen = move || open_host(server);
        match (kind, server) {
            (SourceKind::Mic, _) => open_capture(
                move || resolve_or_default(&reopen()?, id.as_deref(), |h| h.default_input_device(), "microphone"),
                false,
                server == Server::PulseAudio,
                backend,
                sink,
                fault,
            ),
            (SourceKind::System, Server::PipeWire) => open_capture(
                move || {
                    resolve_or_default(
                        &reopen()?,
                        id.as_deref(),
                        |h| h.default_output_device(),
                        "output device",
                    )
                },
                true,
                false,
                "PipeWire (output monitor)".into(),
                sink,
                fault,
            ),
            (SourceKind::System, Server::PulseAudio) => open_capture(
                move || {
                    let id = id.ok_or_else(|| AppError::Audio("No PulseAudio monitor source found".into()))?;
                    resolve_or_default(&reopen()?, Some(&id), |_| None, "monitor source")
                },
                false,
                true,
                "PulseAudio monitor".into(),
                sink,
                fault,
            ),
            (SourceKind::System, Server::Alsa) => Err(AppError::Audio(
                "System audio needs PipeWire or PulseAudio, which isn't running.".into(),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{is_monitor, is_pipewire_pseudo_default};

    #[test]
    fn hides_pipewire_pseudo_defaults() {
        assert!(is_pipewire_pseudo_default("pipewire:output_default"));
        assert!(is_pipewire_pseudo_default("pipewire:sink_default"));
        assert!(!is_pipewire_pseudo_default("pipewire:speakers"));
        assert!(!is_pipewire_pseudo_default("pulseaudio:x_default"));
    }

    #[test]
    fn detects_monitor_sources() {
        assert!(is_monitor(
            "pulseaudio:alsa_output.pci-0000_00_1f.3.analog-stereo.monitor",
            "x"
        ));
        assert!(is_monitor("x", "Monitor of Built-in Audio"));
        assert!(!is_monitor("pulseaudio:alsa_input.usb-mic", "USB Mic"));
    }
}
