//! IPC surface between the WebView UI and the Rust core.
//!
//! Rules:
//! * Every command returns `AppResult<T>` (serialized `{kind, message}` on error).
//! * Anything that can block (keychain, audio hardware) runs on a blocking
//!   worker so the UI thread never stalls.
//! * API keys flow in only; no command ever returns one.

use std::sync::Arc;

use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager, State};

use crate::{
    audio::{
        engine::{AudioEngine, EngineEvent},
        selftest::{self, MicTestResult, SystemTestResult},
        types::{
            CaptureConfig, DeviceInfo, EngineStatus, PermissionReport, PermissionState, SourceKind, SystemAudioSupport,
        },
    },
    error::{AppError, AppResult},
    secrets::ApiKeys,
    sidecar::{Backend, BackendInfo},
};

pub const EVENT_AUDIO_LEVEL: &str = "audio://level";
pub const EVENT_AUDIO_SOURCE: &str = "audio://source";
pub const EVENT_AUDIO_ENGINE: &str = "audio://engine";
pub const EVENT_AUDIO_DEVICES: &str = "audio://devices";

/// Forward engine events to the WebView.
pub fn engine_emitter(app: AppHandle) -> crate::audio::engine::Emit {
    Arc::new(move |evt| {
        let _ = match evt {
            EngineEvent::Level(l) => app.emit(EVENT_AUDIO_LEVEL, l),
            EngineEvent::Source(s) => app.emit(EVENT_AUDIO_SOURCE, s),
            EngineEvent::Engine(e) => app.emit(EVENT_AUDIO_ENGINE, e),
            EngineEvent::DevicesChanged => app.emit(EVENT_AUDIO_DEVICES, ()),
        };
    })
}

type Engine<'a> = State<'a, Arc<AudioEngine>>;

async fn blocking<T, F>(f: F) -> AppResult<T>
where
    T: Send + 'static,
    F: FnOnce() -> AppResult<T> + Send + 'static,
{
    tauri::async_runtime::spawn_blocking(f)
        .await
        .map_err(|e| AppError::Internal(e.to_string()))?
}

// ── App info ────────────────────────────────────────────────────────────────

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AppInfo {
    version: String,
    os: &'static str,
    arch: &'static str,
    data_dir: String,
}

#[tauri::command]
pub fn app_info(app: AppHandle) -> AppResult<AppInfo> {
    let data_dir = app
        .path()
        .app_config_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    Ok(AppInfo {
        version: app.package_info().version.to_string(),
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        data_dir,
    })
}

// ── Backend sidecar ─────────────────────────────────────────────────────────

/// Connection details for the local FastAPI backend (URL + per-launch token).
#[tauri::command]
pub fn backend_info(backend: State<'_, Backend>) -> BackendInfo {
    backend.info()
}

#[tauri::command]
pub fn backend_restart(backend: State<'_, Backend>) {
    backend.restart();
}

// ── API keys (OS keychain) ──────────────────────────────────────────────────

#[tauri::command]
pub async fn api_key_status(keys: State<'_, Arc<ApiKeys>>, provider: String) -> AppResult<bool> {
    let keys = keys.inner().clone();
    blocking(move || keys.has(&provider)).await
}

#[tauri::command]
pub async fn set_api_key(keys: State<'_, Arc<ApiKeys>>, provider: String, key: String) -> AppResult<()> {
    let keys = keys.inner().clone();
    blocking(move || keys.set(&provider, &key)).await
}

#[tauri::command]
pub async fn delete_api_key(
    keys: State<'_, Arc<ApiKeys>>,
    backend: State<'_, Backend>,
    provider: String,
) -> AppResult<()> {
    let keys = keys.inner().clone();
    let backend = backend.inner().clone();
    blocking(move || {
        keys.delete(&provider)?;
        backend.push_secret(&provider, None)
    })
    .await
}

// ── Audio ───────────────────────────────────────────────────────────────────

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioOverview {
    host: String,
    devices: Vec<DeviceInfo>,
    default_mic_id: Option<String>,
    default_system_id: Option<String>,
    system_support: SystemAudioSupport,
    permissions: PermissionReport,
    status: EngineStatus,
}

/// Everything the audio settings page needs in one round-trip.
#[tauri::command]
pub async fn audio_overview(engine: Engine<'_>) -> AppResult<AudioOverview> {
    let engine = engine.inner().clone();
    blocking(move || {
        let b = engine.backend();
        Ok(AudioOverview {
            host: b.host_name(),
            devices: b.list_devices()?,
            default_mic_id: b.default_device_id(SourceKind::Mic),
            default_system_id: b.default_device_id(SourceKind::System),
            system_support: b.system_audio_support(),
            permissions: b.permissions(),
            status: engine.status(),
        })
    })
    .await
}

#[tauri::command]
pub async fn audio_request_permission(engine: Engine<'_>, source: SourceKind) -> AppResult<PermissionState> {
    let engine = engine.inner().clone();
    blocking(move || Ok(engine.backend().request_permission(source))).await
}

#[tauri::command]
pub fn audio_open_privacy_settings(app: AppHandle, engine: Engine<'_>, source: SourceKind) -> AppResult<()> {
    use tauri_plugin_opener::OpenerExt;
    let url = engine
        .backend()
        .privacy_settings_url(source)
        .ok_or_else(|| AppError::InvalidInput("This platform has no privacy settings page for that source".into()))?;
    app.opener()
        .open_url(url, None::<&str>)
        .map_err(|e| AppError::Internal(e.to_string()))
}

#[tauri::command]
pub async fn audio_start(engine: Engine<'_>, config: CaptureConfig) -> AppResult<EngineStatus> {
    let engine = engine.inner().clone();
    blocking(move || engine.start(config)).await
}

#[tauri::command]
pub async fn audio_stop(engine: Engine<'_>) -> AppResult<EngineStatus> {
    let engine = engine.inner().clone();
    blocking(move || {
        engine.stop();
        Ok(engine.status())
    })
    .await
}

#[tauri::command]
pub async fn audio_set_paused(engine: Engine<'_>, paused: bool) -> AppResult<EngineStatus> {
    let engine = engine.inner().clone();
    blocking(move || engine.set_paused(paused)).await
}

#[tauri::command]
pub fn audio_status(engine: Engine<'_>) -> EngineStatus {
    engine.status()
}

#[tauri::command]
pub async fn audio_test_microphone(engine: Engine<'_>, seconds: Option<u64>) -> AppResult<MicTestResult> {
    let engine = engine.inner().clone();
    blocking(move || selftest::test_microphone(&engine, seconds.unwrap_or(3))).await
}

#[tauri::command]
pub async fn audio_test_system(engine: Engine<'_>) -> AppResult<SystemTestResult> {
    let engine = engine.inner().clone();
    blocking(move || selftest::test_system_audio(&engine)).await
}

/// Needed on macOS after granting Screen & System Audio Recording.
#[tauri::command]
pub fn app_restart(app: AppHandle) {
    app.restart();
}

// ── Floating answer window ──────────────────────────────────────────────────

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OverlayState {
    visible: bool,
    shortcut: &'static str,
}

#[tauri::command]
pub fn overlay_show(app: AppHandle) -> AppResult<OverlayState> {
    crate::overlay::show(&app)?;
    Ok(OverlayState {
        visible: true,
        shortcut: crate::overlay::DEFAULT_SHORTCUT,
    })
}

#[tauri::command]
pub fn overlay_hide(app: AppHandle) -> AppResult<OverlayState> {
    crate::overlay::hide(&app)?;
    Ok(OverlayState {
        visible: false,
        shortcut: crate::overlay::DEFAULT_SHORTCUT,
    })
}

#[tauri::command]
pub fn overlay_toggle(app: AppHandle) -> AppResult<OverlayState> {
    let visible = crate::overlay::toggle(&app)?;
    let _ = app.emit("overlay://visibility", visible);
    Ok(OverlayState {
        visible,
        shortcut: crate::overlay::DEFAULT_SHORTCUT,
    })
}

#[tauri::command]
pub fn overlay_state(app: AppHandle) -> OverlayState {
    OverlayState {
        visible: crate::overlay::is_visible(&app),
        shortcut: crate::overlay::DEFAULT_SHORTCUT,
    }
}
