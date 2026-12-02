//! Supervisor for the Python/FastAPI backend sidecar.
//!
//! * Spawns the backend with a per-launch random token, the OS app-data dir,
//!   and (once) the legacy Phase-1 settings file for import.
//! * Waits for the `{"event":"ready","port":N}` line on stdout.
//! * Pushes API keys from the OS keychain over the child's stdin — keys never
//!   touch disk, env vars, or the WebView.
//! * Restarts the backend with backoff if it crashes; gives up after
//!   `MAX_RESTARTS` and reports the last stderr lines to the UI.
//! * Closing stdin is the shutdown signal (the child also exits by itself if
//!   this process dies), followed by a hard kill after a grace period.

use std::{
    collections::VecDeque,
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    process::{Child, ChildStdin, Command, Stdio},
    sync::{Arc, Mutex, mpsc},
    thread,
    time::{Duration, Instant},
};

use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager};

use crate::{
    error::{AppError, AppResult},
    secrets::{ApiKeys, KEYED_PROVIDERS},
};

pub const EVENT_BACKEND_STATUS: &str = "backend://status";
const READY_TIMEOUT: Duration = Duration::from_secs(90);
const MAX_RESTARTS: u32 = 3;
const STDERR_TAIL: usize = 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum BackendState {
    Starting,
    Ready,
    Crashed,
    Stopped,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BackendInfo {
    pub state: BackendState,
    pub base_url: Option<String>,
    pub ws_url: Option<String>,
    pub token: Option<String>,
    pub message: Option<String>,
}

struct Inner {
    info: BackendInfo,
    stdin: Option<ChildStdin>,
    kill_tx: Option<mpsc::Sender<()>>,
    /// Bumped on every (re)start so stale supervisor threads can tell they're obsolete.
    generation: u64,
    restarts: u32,
    shutting_down: bool,
}

#[derive(Clone)]
pub struct Backend {
    app: AppHandle,
    inner: Arc<Mutex<Inner>>,
}

impl Backend {
    pub fn new(app: AppHandle) -> Self {
        Self {
            app,
            inner: Arc::new(Mutex::new(Inner {
                info: BackendInfo {
                    state: BackendState::Stopped,
                    base_url: None,
                    ws_url: None,
                    token: None,
                    message: None,
                },
                stdin: None,
                kill_tx: None,
                generation: 0,
                restarts: 0,
                shutting_down: false,
            })),
        }
    }

    pub fn info(&self) -> BackendInfo {
        self.inner.lock().unwrap().info.clone()
    }

    fn set_info(&self, generation: u64, info: BackendInfo) {
        let mut g = self.inner.lock().unwrap();
        if g.generation != generation {
            return;
        }
        g.info = info.clone();
        drop(g);
        let _ = self.app.emit(EVENT_BACKEND_STATUS, info);
    }

    /// Start (or restart) the backend on a background thread.
    pub fn start(&self) {
        let generation = {
            let mut g = self.inner.lock().unwrap();
            g.generation += 1;
            g.shutting_down = false;
            if let Some(tx) = g.kill_tx.take() {
                let _ = tx.send(());
            }
            g.stdin = None;
            g.generation
        };
        let this = self.clone();
        thread::Builder::new()
            .name("backend-supervisor".into())
            .spawn(move || this.run(generation))
            .expect("spawn backend supervisor");
    }

    /// Manual restart from the UI: resets the crash counter.
    pub fn restart(&self) {
        self.inner.lock().unwrap().restarts = 0;
        self.start();
    }

    pub fn shutdown(&self) {
        let (stdin, kill_tx) = {
            let mut g = self.inner.lock().unwrap();
            g.shutting_down = true;
            g.generation += 1;
            (g.stdin.take(), g.kill_tx.take())
        };
        drop(stdin); // EOF → backend exits on its own
        if let Some(tx) = kill_tx {
            // Supervisor kills after the grace period if it is still alive.
            let _ = tx.send(());
        }
    }

    /// Send one control message to the backend (best effort).
    fn send_control(&self, msg: &serde_json::Value) -> AppResult<()> {
        let mut g = self.inner.lock().unwrap();
        let Some(stdin) = g.stdin.as_mut() else {
            return Ok(()); // not running; secrets are pushed again on next start
        };
        let mut line = serde_json::to_vec(msg)?;
        line.push(b'\n');
        stdin.write_all(&line)?;
        stdin.flush()?;
        Ok(())
    }

    pub fn push_secret(&self, provider: &str, value: Option<&str>) -> AppResult<()> {
        self.send_control(&serde_json::json!({ "type": "secret", "provider": provider, "value": value }))
    }

    fn push_all_secrets(&self) {
        let keys = self.app.state::<Arc<ApiKeys>>();
        for provider in KEYED_PROVIDERS {
            match keys.get(provider) {
                Ok(Some(v)) => {
                    let _ = self.push_secret(provider, Some(&v));
                }
                Ok(None) => {}
                Err(e) => {
                    tracing::warn!(provider, error = %e, "could not read API key from keychain")
                }
            }
        }
    }

    fn run(&self, generation: u64) {
        let token = random_token();
        self.set_info(
            generation,
            BackendInfo {
                state: BackendState::Starting,
                base_url: None,
                ws_url: None,
                token: None,
                message: None,
            },
        );

        let tail = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_TAIL)));
        let result = self.spawn(&token).and_then(|child| self.await_ready(child, &tail));
        let (mut child, port) = match result {
            Ok(v) => v,
            Err(e) => return self.on_exit(generation, e.to_string(), &tail),
        };

        let (kill_tx, kill_rx) = mpsc::channel();
        {
            let mut g = self.inner.lock().unwrap();
            if g.generation != generation {
                let _ = child.kill();
                return;
            }
            g.stdin = child.stdin.take();
            g.kill_tx = Some(kill_tx);
        }
        self.push_all_secrets();
        let base = format!("http://127.0.0.1:{port}");
        tracing::info!(%base, "backend ready");
        self.set_info(
            generation,
            BackendInfo {
                state: BackendState::Ready,
                ws_url: Some(format!("ws://127.0.0.1:{port}/ws")),
                base_url: Some(base),
                token: Some(token),
                message: None,
            },
        );
        self.inner.lock().unwrap().restarts = 0;

        // Supervise until exit or kill request.
        let status = loop {
            if kill_rx.try_recv().is_ok() {
                let deadline = Instant::now() + Duration::from_secs(3);
                while Instant::now() < deadline {
                    if let Ok(Some(_)) = child.try_wait() {
                        return;
                    }
                    thread::sleep(Duration::from_millis(50));
                }
                let _ = child.kill();
                let _ = child.wait();
                return;
            }
            match child.try_wait() {
                Ok(Some(s)) => break s.to_string(),
                Ok(None) => thread::sleep(Duration::from_millis(250)),
                Err(e) => break e.to_string(),
            }
        };
        self.on_exit(generation, format!("backend exited unexpectedly ({status})"), &tail);
    }

    fn on_exit(&self, generation: u64, reason: String, tail: &Arc<Mutex<VecDeque<String>>>) {
        let (stale, attempt) = {
            let mut g = self.inner.lock().unwrap();
            let stale = g.generation != generation || g.shutting_down;
            if !stale {
                g.stdin = None;
                g.kill_tx = None;
                g.restarts += 1;
            }
            (stale, g.restarts)
        };
        if stale {
            return;
        }
        let tail_text = tail.lock().unwrap().iter().cloned().collect::<Vec<_>>().join("\n");
        tracing::error!(%reason, attempt, stderr = %tail_text, "backend failure");
        if attempt <= MAX_RESTARTS {
            self.set_info(
                generation,
                BackendInfo {
                    state: BackendState::Starting,
                    base_url: None,
                    ws_url: None,
                    token: None,
                    message: Some(format!("{reason}; restarting (attempt {attempt}/{MAX_RESTARTS})")),
                },
            );
            thread::sleep(Duration::from_secs(1 << (attempt - 1)));
            if self.inner.lock().unwrap().generation == generation {
                self.start();
            }
        } else {
            let message = if tail_text.is_empty() {
                reason
            } else {
                format!("{reason}\n\n{tail_text}")
            };
            self.set_info(
                generation,
                BackendInfo {
                    state: BackendState::Crashed,
                    base_url: None,
                    ws_url: None,
                    token: None,
                    message: Some(message),
                },
            );
        }
    }

    fn spawn(&self, token: &str) -> AppResult<Child> {
        let (program, args, cwd) = backend_command(&self.app)?;
        let paths = self.app.path();
        let data_dir = paths.app_data_dir().map_err(|e| AppError::Internal(e.to_string()))?;
        let legacy = paths.app_config_dir().ok().map(|d| d.join("settings.json"));

        let mut cmd = Command::new(&program);
        cmd.args(&args)
            .env("IC_DATA_DIR", &data_dir)
            .env("IC_TOKEN", token)
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(l) = legacy {
            cmd.env("IC_LEGACY_SETTINGS", l);
        }
        if let Some(cwd) = cwd {
            cmd.current_dir(cwd);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        tracing::info!(program = %program.display(), "starting backend");
        cmd.spawn()
            .map_err(|e| AppError::Internal(format!("could not start backend '{}': {e}", program.display())))
    }

    fn await_ready(&self, mut child: Child, tail: &Arc<Mutex<VecDeque<String>>>) -> AppResult<(Child, u16)> {
        let stdout = child.stdout.take().expect("piped stdout");
        let stderr = child.stderr.take().expect("piped stderr");

        let tail_w = tail.clone();
        thread::Builder::new()
            .name("backend-stderr".into())
            .spawn(move || {
                for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                    tracing::info!(target: "backend", "{line}");
                    let mut t = tail_w.lock().unwrap();
                    if t.len() == STDERR_TAIL {
                        t.pop_front();
                    }
                    t.push_back(line);
                }
            })
            .map_err(|e| AppError::Internal(e.to_string()))?;

        let (tx, rx) = mpsc::channel();
        thread::Builder::new()
            .name("backend-stdout".into())
            .spawn(move || {
                let mut lines = BufReader::new(stdout).lines();
                let port = lines.by_ref().map_while(Result::ok).find_map(|l| parse_ready(&l));
                let _ = tx.send(port);
                for line in lines.map_while(Result::ok) {
                    tracing::debug!(target: "backend", "stdout: {line}");
                }
            })
            .map_err(|e| AppError::Internal(e.to_string()))?;

        match rx.recv_timeout(READY_TIMEOUT) {
            Ok(Some(port)) => Ok((child, port)),
            Ok(None) => {
                let _ = child.wait();
                Err(AppError::Internal("backend exited before becoming ready".into()))
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                Err(AppError::Internal("backend did not become ready in time".into()))
            }
        }
    }
}

pub fn parse_ready(line: &str) -> Option<u16> {
    let v: serde_json::Value = serde_json::from_str(line.trim()).ok()?;
    (v.get("event")?.as_str()? == "ready")
        .then(|| v.get("port")?.as_u64())??
        .try_into()
        .ok()
}

fn random_token() -> String {
    let mut buf = [0u8; 32];
    getrandom::fill(&mut buf).expect("OS RNG unavailable");
    buf.iter().map(|b| format!("{b:02x}")).collect()
}

/// Resolve how to launch the backend.
///
/// * `IC_BACKEND_CMD` env var (whitespace-separated) overrides everything.
/// * Debug builds run `backend/.venv` Python directly (`python -m app.main`).
/// * Release builds run the frozen PyInstaller bundle shipped as a resource.
fn backend_command(app: &AppHandle) -> AppResult<(PathBuf, Vec<String>, Option<PathBuf>)> {
    if let Ok(custom) = std::env::var("IC_BACKEND_CMD") {
        let mut parts = custom.split_whitespace().map(String::from);
        let program = parts
            .next()
            .ok_or_else(|| AppError::InvalidInput("IC_BACKEND_CMD is empty".into()))?;
        return Ok((program.into(), parts.collect(), None));
    }

    if cfg!(debug_assertions) {
        let backend_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("backend");
        let python = if cfg!(windows) {
            backend_dir.join(".venv").join("Scripts").join("python.exe")
        } else {
            backend_dir.join(".venv").join("bin").join("python")
        };
        if !python.exists() {
            return Err(AppError::Internal(format!(
                "Python venv not found at {}. Run `npm run backend:setup`.",
                python.display()
            )));
        }
        return Ok((python, vec!["-m".into(), "app.main".into()], Some(backend_dir)));
    }

    let exe = if cfg!(windows) { "ic-backend.exe" } else { "ic-backend" };
    let path = app
        .path()
        .resource_dir()
        .map_err(|e| AppError::Internal(e.to_string()))?
        .join("backend")
        .join("ic-backend")
        .join(exe);
    if !path.exists() {
        return Err(AppError::Internal(format!(
            "bundled backend missing at {}",
            path.display()
        )));
    }
    Ok((path, vec![], None))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ready_line() {
        assert_eq!(parse_ready(r#"{"event":"ready","port":49675}"#), Some(49675));
        assert_eq!(parse_ready(" {\"event\":\"ready\",\"port\":1}\n"), Some(1));
        assert_eq!(parse_ready(r#"{"event":"other","port":1}"#), None);
        assert_eq!(parse_ready(r#"{"event":"ready","port":70000}"#), None);
        assert_eq!(parse_ready("INFO starting"), None);
    }

    #[test]
    fn tokens_are_random_hex() {
        let (a, b) = (random_token(), random_token());
        assert_eq!(a.len(), 64);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(a, b);
    }
}
