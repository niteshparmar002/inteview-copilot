//! Floating answer window: always on top, resizable, draggable, adjustable
//! opacity (transparent window + CSS alpha where the OS compositor supports
//! it). It is deliberately *visible*: it appears in screen sharing like any
//! other window and shows capture status — no hidden or stealth modes.

use tauri::{AppHandle, Manager, WebviewUrl, WebviewWindow, WebviewWindowBuilder};

use crate::error::{AppError, AppResult};

pub const LABEL: &str = "overlay";
pub const DEFAULT_SHORTCUT: &str = "CmdOrCtrl+Shift+Space";

fn create(app: &AppHandle) -> AppResult<WebviewWindow> {
    WebviewWindowBuilder::new(app, LABEL, WebviewUrl::App("index.html?window=overlay".into()))
        .title("Interview Copilot — Suggested answer")
        .inner_size(440.0, 320.0)
        .min_inner_size(280.0, 160.0)
        .always_on_top(true)
        .decorations(false)
        .transparent(true)
        .resizable(true)
        .visible_on_all_workspaces(true)
        .focused(false)
        .build()
        .map_err(|e| AppError::Internal(format!("could not open the answer window: {e}")))
}

pub fn show(app: &AppHandle) -> AppResult<()> {
    let w = match app.get_webview_window(LABEL) {
        Some(w) => w,
        None => create(app)?,
    };
    w.show().map_err(|e| AppError::Internal(e.to_string()))?;
    Ok(())
}

pub fn hide(app: &AppHandle) -> AppResult<()> {
    if let Some(w) = app.get_webview_window(LABEL) {
        w.hide().map_err(|e| AppError::Internal(e.to_string()))?;
    }
    Ok(())
}

pub fn toggle(app: &AppHandle) -> AppResult<bool> {
    match app.get_webview_window(LABEL) {
        Some(w) if w.is_visible().unwrap_or(false) => {
            hide(app)?;
            Ok(false)
        }
        _ => {
            show(app)?;
            Ok(true)
        }
    }
}

pub fn is_visible(app: &AppHandle) -> bool {
    app.get_webview_window(LABEL)
        .and_then(|w| w.is_visible().ok())
        .unwrap_or(false)
}
