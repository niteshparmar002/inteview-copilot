//! Interview Copilot — Tauri shell (Rust).
//!
//! Owns native concerns: windows, tray, lifecycle, audio capture, the OS
//! keychain, and supervising the Python backend sidecar. Domain logic
//! (STT, AI, sessions, storage) lives in the backend — see docs/ARCHITECTURE.md.

mod audio;
mod commands;
mod error;
mod overlay;
mod secrets;
mod sidecar;

use std::sync::Arc;

use tauri::{
    Emitter, Manager, RunEvent, WindowEvent,
    menu::{Menu, MenuItem},
    tray::TrayIconBuilder,
};
use tracing_subscriber::EnvFilter;

use crate::{
    audio::{engine::AudioEngine, platform::platform_backend},
    secrets::{ApiKeys, KeyringStore},
    sidecar::Backend,
};

fn init_logging() {
    let filter = EnvFilter::try_from_env("INTERVIEW_COPILOT_LOG")
        .unwrap_or_else(|_| EnvFilter::new("info,interview_copilot_lib=debug"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .try_init();
}

fn show_main(app: &tauri::AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.unminimize();
        let _ = w.show();
        let _ = w.set_focus();
    }
}

fn build_tray(app: &tauri::App) -> tauri::Result<()> {
    let show = MenuItem::with_id(app, "show", "Show Interview Copilot", true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "quit", "Quit", true, Some("CmdOrCtrl+Q"))?;
    let menu = Menu::with_items(app, &[&show, &quit])?;
    let mut tray = TrayIconBuilder::with_id("main")
        .tooltip("Interview Copilot")
        .menu(&menu)
        .on_menu_event(|app, event| match event.id.as_ref() {
            "show" => show_main(app),
            "quit" => app.exit(0),
            _ => {}
        });
    if let Some(icon) = app.default_window_icon() {
        tray = tray.icon(icon.clone());
    }
    tray.build(app)?;
    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    init_logging();

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_clipboard_manager::init())
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(|app, _shortcut, event| {
                    if event.state() == tauri_plugin_global_shortcut::ShortcutState::Pressed
                        && let Ok(visible) = overlay::toggle(app)
                    {
                        let _ = app.emit("overlay://visibility", visible);
                    }
                })
                .build(),
        )
        .setup(|app| {
            app.manage(Arc::new(ApiKeys::new(Box::new(KeyringStore))));
            let engine = Arc::new(AudioEngine::new(platform_backend(), commands::engine_emitter(app.handle().clone())));
            let backend = Backend::new(app.handle().clone());
            backend.start();
            // Captured chunks → local backend for transcription.
            audio::uplink::start(&engine, backend.clone());
            app.manage(engine);
            app.manage(backend);
            {
                use tauri_plugin_global_shortcut::GlobalShortcutExt;
                if let Err(e) = app.global_shortcut().register(overlay::DEFAULT_SHORTCUT) {
                    tracing::warn!(error = %e, shortcut = overlay::DEFAULT_SHORTCUT, "could not register overlay shortcut");
                }
            }
            if let Err(e) = build_tray(app) {
                // Some Linux desktops have no tray; the app must still work.
                tracing::warn!(error = %e, "system tray unavailable");
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::app_info,
            commands::backend_info,
            commands::backend_restart,
            commands::api_key_status,
            commands::set_api_key,
            commands::delete_api_key,
            commands::audio_overview,
            commands::audio_request_permission,
            commands::audio_open_privacy_settings,
            commands::audio_start,
            commands::audio_stop,
            commands::audio_set_paused,
            commands::audio_status,
            commands::audio_test_microphone,
            commands::audio_test_system,
            commands::app_restart,
            commands::overlay_show,
            commands::overlay_hide,
            commands::overlay_toggle,
            commands::overlay_state,
        ])
        .build(tauri::generate_context!())
        .expect("error while building Interview Copilot");

    app.run(|handle, event| {
        // Closing the main window quits the app (and the answer window with it).
        if let RunEvent::WindowEvent {
            label,
            event: WindowEvent::Destroyed,
            ..
        } = &event
            && label == "main"
        {
            handle.exit(0);
        }
        if let RunEvent::Exit = event {
            handle.state::<Arc<AudioEngine>>().stop();
            handle.state::<Backend>().shutdown();
        }
    });
}
