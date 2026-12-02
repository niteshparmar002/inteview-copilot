//! Windows adapter: WASAPI for microphones, WASAPI loopback for system output.

use cpal::traits::{DeviceTrait, HostTrait};

use crate::audio::{
    backend::{AudioBackend, FaultSink, OpenedStream, SampleSink},
    cpal_backend::{device_id, enumerate, open_capture, resolve_or_default},
    types::{DeviceInfo, PermissionReport, PermissionState, SourceKind, SystemAudioSupport},
};
use crate::error::AppResult;

pub struct WindowsBackend;

impl WindowsBackend {
    pub fn new() -> Self {
        Self
    }
    fn host() -> cpal::Host {
        cpal::default_host() // WASAPI
    }
}

impl AudioBackend for WindowsBackend {
    fn host_name(&self) -> String {
        "WASAPI".into()
    }

    fn list_devices(&self) -> AppResult<Vec<DeviceInfo>> {
        let host = Self::host();
        enumerate(
            &host,
            |d, _, _| {
                // WASAPI endpoints are directional: capture endpoints are mics,
                // render endpoints can be recorded via loopback.
                if d.supports_input() {
                    Some((SourceKind::Mic, "WASAPI".into()))
                } else if d.supports_output() {
                    Some((SourceKind::System, "WASAPI loopback".into()))
                } else {
                    None
                }
            },
            self.default_device_id(SourceKind::Mic),
            self.default_device_id(SourceKind::System),
        )
    }

    fn default_device_id(&self, kind: SourceKind) -> Option<String> {
        let host = Self::host();
        match kind {
            SourceKind::Mic => host.default_input_device(),
            SourceKind::System => host.default_output_device(),
        }
        .as_ref()
        .and_then(device_id)
    }

    fn system_audio_support(&self) -> SystemAudioSupport {
        let has_output = Self::host().default_output_device().is_some();
        SystemAudioSupport {
            available: has_output,
            backend: Some("WASAPI loopback".into()),
            reason: (!has_output).then(|| "No playback (output) device is enabled.".into()),
            troubleshooting: vec![
                "Make sure the call audio plays through the output device selected here.".into(),
                "Open Sound settings → Output and check the device is enabled and not muted.".into(),
                "Bluetooth headsets in \"Hands-Free\" mode may expose a separate output — pick the one the call uses.".into(),
                "Exclusive-mode apps can block loopback: Sound Control Panel → device → Advanced → untick \"Allow applications to take exclusive control\".".into(),
            ],
        }
    }

    fn permissions(&self) -> PermissionReport {
        PermissionReport {
            // Desktop apps can't query the consent store reliably; a denial
            // surfaces as a permission error when capture starts.
            microphone: PermissionState::Unknown,
            system_audio: PermissionState::NotRequired,
            restart_required: false,
        }
    }

    fn request_permission(&self, _kind: SourceKind) -> PermissionState {
        PermissionState::Unknown
    }

    fn privacy_settings_url(&self, kind: SourceKind) -> Option<&'static str> {
        match kind {
            SourceKind::Mic => Some("ms-settings:privacy-microphone"),
            SourceKind::System => Some("ms-settings:sound"),
        }
    }

    fn open(&self, kind: SourceKind, id: Option<&str>, sink: SampleSink, fault: FaultSink) -> AppResult<OpenedStream> {
        let id = id.map(str::to_owned);
        match kind {
            SourceKind::Mic => open_capture(
                move || resolve_or_default(&Self::host(), id.as_deref(), |h| h.default_input_device(), "microphone"),
                false,
                false,
                "WASAPI".into(),
                sink,
                fault,
            ),
            SourceKind::System => open_capture(
                move || {
                    resolve_or_default(
                        &Self::host(),
                        id.as_deref(),
                        |h| h.default_output_device(),
                        "output device",
                    )
                },
                true,
                false,
                "WASAPI loopback".into(),
                sink,
                fault,
            ),
        }
    }
}
