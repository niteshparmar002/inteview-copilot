//! Platform-independent audio types shared by every adapter.

use serde::{Deserialize, Serialize};

/// Internal PCM format for transcription: 16 kHz, mono, signed 16-bit.
pub const TARGET_SAMPLE_RATE: u32 = 16_000;
pub const MIN_CHUNK_MS: u32 = 20;
pub const MAX_CHUNK_MS: u32 = 2_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SourceKind {
    /// The user's microphone.
    Mic,
    /// What the computer is playing (the interviewer on a call).
    System,
}

impl SourceKind {
    pub fn label(self) -> &'static str {
        match self {
            SourceKind::Mic => "microphone",
            SourceKind::System => "system audio",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CaptureMode {
    Mic,
    System,
    Both,
}

impl CaptureMode {
    pub fn sources(self) -> &'static [SourceKind] {
        match self {
            CaptureMode::Mic => &[SourceKind::Mic],
            CaptureMode::System => &[SourceKind::System],
            CaptureMode::Both => &[SourceKind::Mic, SourceKind::System],
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct CaptureConfig {
    pub mode: CaptureMode,
    /// `None` = follow the OS default device (and switch when it changes).
    pub mic_device_id: Option<String>,
    pub system_device_id: Option<String>,
    pub chunk_ms: u32,
}

impl CaptureConfig {
    pub fn validate(&self) -> crate::error::AppResult<()> {
        if !(MIN_CHUNK_MS..=MAX_CHUNK_MS).contains(&self.chunk_ms) {
            return Err(crate::error::AppError::InvalidInput(format!(
                "chunk duration must be between {MIN_CHUNK_MS} and {MAX_CHUNK_MS} ms"
            )));
        }
        Ok(())
    }

    pub fn device_for(&self, kind: SourceKind) -> Option<&str> {
        match kind {
            SourceKind::Mic => self.mic_device_id.as_deref(),
            SourceKind::System => self.system_device_id.as_deref(),
        }
    }

    pub fn chunk_samples(&self) -> usize {
        (TARGET_SAMPLE_RATE as usize * self.chunk_ms as usize) / 1000
    }
}

/// One timestamped block of 16 kHz mono PCM16 from a single source.
/// Mic and system chunks are never mixed; consumers align them by `start_us`.
#[derive(Debug, Clone)]
pub struct AudioChunk {
    pub source: SourceKind,
    /// Per-source sequence number, starting at 0 for each capture session.
    pub seq: u64,
    /// Start of the first sample, in µs since the capture session began
    /// (shared clock for both sources).
    pub start_us: u64,
    /// Wall-clock time of the first sample (Unix epoch, ms).
    pub wall_clock_ms: u64,
    pub sample_rate: u32,
    /// True if there is a gap before this chunk (pause, reconnect, overflow).
    pub discontinuity: bool,
    pub samples: Vec<i16>,
}

/// Binary frame for streaming chunks to the speech backend (little-endian):
///
/// | bytes | field                                   |
/// |-------|-----------------------------------------|
/// | 4     | magic `ICA1`                            |
/// | 1     | version (1)                             |
/// | 1     | source (0 = mic, 1 = system)            |
/// | 1     | flags (bit 0 = discontinuity)           |
/// | 1     | reserved                                |
/// | 8     | seq (u64)                               |
/// | 8     | start_us (u64)                          |
/// | 8     | wall_clock_ms (u64)                     |
/// | 4     | sample_rate (u32)                       |
/// | 4     | sample count n (u32)                    |
/// | 2·n   | samples (i16)                           |
///
/// Mirrored by `backend/app/audio_frames.py`.
pub const FRAME_MAGIC: &[u8; 4] = b"ICA1";
pub const FRAME_HEADER_LEN: usize = 40;

impl AudioChunk {
    #[allow(dead_code)] // used by tests and diagnostics
    pub fn duration_us(&self) -> u64 {
        self.samples.len() as u64 * 1_000_000 / self.sample_rate as u64
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(FRAME_HEADER_LEN + self.samples.len() * 2);
        b.extend_from_slice(FRAME_MAGIC);
        b.push(1);
        b.push(match self.source {
            SourceKind::Mic => 0,
            SourceKind::System => 1,
        });
        b.push(self.discontinuity as u8);
        b.push(0);
        b.extend_from_slice(&self.seq.to_le_bytes());
        b.extend_from_slice(&self.start_us.to_le_bytes());
        b.extend_from_slice(&self.wall_clock_ms.to_le_bytes());
        b.extend_from_slice(&self.sample_rate.to_le_bytes());
        b.extend_from_slice(&(self.samples.len() as u32).to_le_bytes());
        for s in &self.samples {
            b.extend_from_slice(&s.to_le_bytes());
        }
        b
    }

    #[cfg(test)]
    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < FRAME_HEADER_LEN || &b[0..4] != FRAME_MAGIC || b[4] != 1 {
            return None;
        }
        let u64_at = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        let u32_at = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let n = u32_at(36) as usize;
        if b.len() != FRAME_HEADER_LEN + 2 * n {
            return None;
        }
        Some(Self {
            source: if b[5] == 0 { SourceKind::Mic } else { SourceKind::System },
            discontinuity: b[6] & 1 == 1,
            seq: u64_at(8),
            start_us: u64_at(16),
            wall_clock_ms: u64_at(24),
            sample_rate: u32_at(32),
            samples: b[40..]
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect(),
        })
    }
}

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct DeviceInfo {
    /// Stable id persisted in settings.
    pub id: String,
    pub name: String,
    pub kind: SourceKind,
    pub is_default: bool,
    /// Human-readable capture technology, e.g. "WASAPI loopback".
    pub backend: String,
}

// Each platform constructs a different subset of these.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum PermissionState {
    Granted,
    Denied,
    NotDetermined,
    Restricted,
    /// The platform doesn't gate this source behind a permission.
    NotRequired,
    /// Can't be queried up front; a denial is reported when capture starts.
    Unknown,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PermissionReport {
    pub microphone: PermissionState,
    pub system_audio: PermissionState,
    /// macOS: permission was just granted but only takes effect after a restart.
    pub restart_required: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SystemAudioSupport {
    pub available: bool,
    pub backend: Option<String>,
    /// Why system audio is unavailable (or caveats when it is).
    pub reason: Option<String>,
    pub troubleshooting: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum SourceState {
    Idle,
    Starting,
    Running,
    Paused,
    /// Device lost or failed; retrying automatically.
    Reconnecting,
    /// Needs user action (e.g. permission denied).
    Error,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceStatus {
    pub kind: SourceKind,
    pub state: SourceState,
    pub device_id: Option<String>,
    pub device_name: Option<String>,
    pub backend: Option<String>,
    pub native_sample_rate: Option<u32>,
    pub native_channels: Option<u16>,
    /// Requested device wasn't available; the OS default is in use.
    pub used_fallback: bool,
    pub error: Option<String>,
    pub permission_denied: bool,
    pub chunks_emitted: u64,
    pub dropped_samples: u64,
    pub reconnects: u32,
}

impl SourceStatus {
    pub fn idle(kind: SourceKind) -> Self {
        Self {
            kind,
            state: SourceState::Idle,
            device_id: None,
            device_name: None,
            backend: None,
            native_sample_rate: None,
            native_channels: None,
            used_fallback: false,
            error: None,
            permission_denied: false,
            chunks_emitted: 0,
            dropped_samples: 0,
            reconnects: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LevelEvent {
    pub source: SourceKind,
    pub rms_dbfs: f32,
    pub peak_dbfs: f32,
    pub clipping: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineStatus {
    pub active: bool,
    pub paused: bool,
    pub config: Option<CaptureConfig>,
    pub sources: Vec<SourceStatus>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_map_to_sources() {
        assert_eq!(CaptureMode::Mic.sources(), &[SourceKind::Mic]);
        assert_eq!(CaptureMode::System.sources(), &[SourceKind::System]);
        assert_eq!(CaptureMode::Both.sources(), &[SourceKind::Mic, SourceKind::System]);
    }

    #[test]
    fn config_validation_and_chunk_size() {
        let mut c = CaptureConfig {
            mode: CaptureMode::Both,
            mic_device_id: None,
            system_device_id: None,
            chunk_ms: 100,
        };
        assert!(c.validate().is_ok());
        assert_eq!(c.chunk_samples(), 1600);
        c.chunk_ms = 5;
        assert!(c.validate().is_err());
        c.chunk_ms = 5000;
        assert!(c.validate().is_err());
    }

    #[test]
    fn frame_roundtrip_and_layout() {
        let c = AudioChunk {
            source: SourceKind::System,
            seq: 7,
            start_us: 1_500_000,
            wall_clock_ms: 1_764_600_000_000,
            sample_rate: 16_000,
            discontinuity: true,
            samples: vec![0, 1, -1, i16::MAX, i16::MIN],
        };
        let b = c.encode();
        assert_eq!(b.len(), FRAME_HEADER_LEN + 10);
        assert_eq!(&b[..4], b"ICA1");
        assert_eq!((b[5], b[6]), (1, 1));
        let d = AudioChunk::decode(&b).unwrap();
        assert_eq!(
            (
                d.source,
                d.seq,
                d.start_us,
                d.wall_clock_ms,
                d.sample_rate,
                d.discontinuity
            ),
            (
                c.source,
                c.seq,
                c.start_us,
                c.wall_clock_ms,
                c.sample_rate,
                c.discontinuity
            )
        );
        assert_eq!(d.samples, c.samples);
        assert_eq!(c.duration_us(), 312);
        assert!(AudioChunk::decode(&b[..b.len() - 1]).is_none());
        // Golden bytes shared with the Python decoder test.
        std::fs::create_dir_all(concat!(env!("CARGO_MANIFEST_DIR"), "/../backend/tests/fixtures")).unwrap();
        std::fs::write(
            concat!(env!("CARGO_MANIFEST_DIR"), "/../backend/tests/fixtures/chunk_v1.bin"),
            &b,
        )
        .unwrap();
    }

    #[test]
    fn camel_case_wire_format() {
        let c: CaptureConfig =
            serde_json::from_str(r#"{"mode":"both","micDeviceId":null,"systemDeviceId":"x","chunkMs":250}"#).unwrap();
        assert_eq!(c.system_device_id.as_deref(), Some("x"));
        assert_eq!(serde_json::to_value(SourceState::Reconnecting).unwrap(), "reconnecting");
    }
}
