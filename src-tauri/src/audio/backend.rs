//! The platform-independent adapter interface.
//!
//! Each OS provides an `AudioBackend`. Adapters deliver **mono `f32` at the
//! device's native rate** to a real-time-safe `SampleSink`; the engine does
//! resampling, PCM16 conversion, chunking, timestamps and recovery once, for
//! every platform.

use std::{
    sync::{Arc, mpsc},
    thread::JoinHandle,
    time::Duration,
};

use super::types::{DeviceInfo, PermissionReport, PermissionState, SourceKind, SystemAudioSupport};
use crate::error::{AppError, AppResult};

/// Called on the OS audio thread with mono samples. Must not block or allocate.
pub type SampleSink = Box<dyn FnMut(&[f32]) + Send>;

#[derive(Debug, Clone)]
pub enum StreamFault {
    /// Device unplugged / invalidated / its configuration changed.
    Disconnected(String),
    /// Access revoked while running.
    PermissionDenied(String),
    Other(String),
}

pub type FaultSink = Arc<dyn Fn(StreamFault) + Send + Sync>;

pub struct StreamMeta {
    pub device_id: Option<String>,
    pub device_name: String,
    pub backend: String,
    pub sample_rate: u32,
    pub channels: u16,
}

/// Control surface of an open stream. Dropping it stops capture and
/// releases the device.
pub trait StreamHandle: Send {
    fn pause(&mut self) -> AppResult<()>;
    fn resume(&mut self) -> AppResult<()>;
}

pub struct OpenedStream {
    pub handle: Box<dyn StreamHandle>,
    pub meta: StreamMeta,
}

pub trait AudioBackend: Send + Sync {
    /// Name of the native audio stack in use, e.g. "PipeWire".
    fn host_name(&self) -> String;
    fn list_devices(&self) -> AppResult<Vec<DeviceInfo>>;
    fn default_device_id(&self, kind: SourceKind) -> Option<String>;
    fn system_audio_support(&self) -> SystemAudioSupport;
    fn permissions(&self) -> PermissionReport;
    /// Trigger the OS permission prompt where one exists. Returns the state
    /// right after asking (prompts are asynchronous on some platforms).
    fn request_permission(&self, kind: SourceKind) -> PermissionState;
    /// Deep link to the relevant OS privacy settings page, if any.
    fn privacy_settings_url(&self, kind: SourceKind) -> Option<&'static str>;
    /// Open `device_id` (or the OS default when `None`).
    fn open(
        &self,
        kind: SourceKind,
        device_id: Option<&str>,
        sink: SampleSink,
        fault: FaultSink,
    ) -> AppResult<OpenedStream>;
}

// ── Owner thread ─────────────────────────────────────────────────────────────
// Native stream objects are `!Send` on several platforms (cpal on macOS,
// ScreenCaptureKit). They are created, controlled and dropped on one
// dedicated thread; the engine talks to it over a channel.

pub trait LocalStream {
    fn pause(&mut self) -> AppResult<()>;
    fn resume(&mut self) -> AppResult<()>;
}

enum OwnerCmd {
    Pause(mpsc::Sender<AppResult<()>>),
    Resume(mpsc::Sender<AppResult<()>>),
    Stop,
}

pub struct OwnedStream {
    tx: mpsc::Sender<OwnerCmd>,
    join: Option<JoinHandle<()>>,
}

impl OwnedStream {
    pub fn spawn<F>(name: &str, make: F) -> AppResult<OpenedStream>
    where
        F: FnOnce() -> AppResult<(Box<dyn LocalStream>, StreamMeta)> + Send + 'static,
    {
        let (ready_tx, ready_rx) = mpsc::sync_channel::<AppResult<StreamMeta>>(1);
        let (tx, rx) = mpsc::channel::<OwnerCmd>();
        let join = std::thread::Builder::new()
            .name(format!("audio-owner-{name}"))
            .spawn(move || {
                let mut stream = match make() {
                    Ok((s, meta)) => {
                        let _ = ready_tx.send(Ok(meta));
                        s
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        OwnerCmd::Pause(ack) => {
                            let _ = ack.send(stream.pause());
                        }
                        OwnerCmd::Resume(ack) => {
                            let _ = ack.send(stream.resume());
                        }
                        OwnerCmd::Stop => break,
                    }
                }
                drop(stream);
            })
            .map_err(|e| AppError::Internal(format!("spawn audio thread: {e}")))?;

        match ready_rx.recv_timeout(Duration::from_secs(15)) {
            Ok(Ok(meta)) => Ok(OpenedStream {
                handle: Box::new(OwnedStream { tx, join: Some(join) }),
                meta,
            }),
            Ok(Err(e)) => {
                let _ = join.join();
                Err(e)
            }
            Err(_) => {
                let _ = tx.send(OwnerCmd::Stop);
                Err(AppError::Audio("Timed out opening the audio device".into()))
            }
        }
    }

    fn call(&self, make: impl FnOnce(mpsc::Sender<AppResult<()>>) -> OwnerCmd) -> AppResult<()> {
        let (ack_tx, ack_rx) = mpsc::channel();
        self.tx
            .send(make(ack_tx))
            .map_err(|_| AppError::Audio("audio stream thread has stopped".into()))?;
        ack_rx
            .recv_timeout(Duration::from_secs(5))
            .map_err(|_| AppError::Audio("audio stream did not respond".into()))?
    }
}

impl StreamHandle for OwnedStream {
    fn pause(&mut self) -> AppResult<()> {
        self.call(OwnerCmd::Pause)
    }
    fn resume(&mut self) -> AppResult<()> {
        self.call(OwnerCmd::Resume)
    }
}

impl Drop for OwnedStream {
    fn drop(&mut self) {
        let _ = self.tx.send(OwnerCmd::Stop);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}
