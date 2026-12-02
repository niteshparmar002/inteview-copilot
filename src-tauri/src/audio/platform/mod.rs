//! Native adapters. Exactly one is compiled per target OS.

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "windows")]
mod windows;

use std::sync::Arc;

use super::backend::AudioBackend;

pub fn platform_backend() -> Arc<dyn AudioBackend> {
    #[cfg(target_os = "macos")]
    return Arc::new(macos::MacBackend::new());
    #[cfg(target_os = "windows")]
    return Arc::new(windows::WindowsBackend::new());
    #[cfg(target_os = "linux")]
    return Arc::new(linux::LinuxBackend::new());
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    compile_error!("Interview Copilot supports macOS, Windows and Linux");
}
