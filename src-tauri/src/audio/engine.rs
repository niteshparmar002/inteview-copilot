//! Capture engine: one worker per source, shared session clock, recovery.
//!
//! ```text
//! adapter (OS thread) ─mono f32 @ native rate─▶ lock-free ring ─▶ worker
//!   worker: resample → 16 kHz → PCM16 → fixed-size chunks (+timestamps)
//!           → chunk taps (STT in Phase 2, self-tests) and 20 Hz level events
//!   watcher: device hot-plug / default-device changes → reopen
//! ```
//!
//! Mic and system audio never mix: each has its own worker, ring and
//! sequence numbers, timestamped against one session clock so later stages
//! can align them.

use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    thread::JoinHandle,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use rtrb::RingBuffer;

use super::{
    backend::{AudioBackend, OpenedStream, StreamFault},
    dsp::{Chunker, SincResampler, compute_levels},
    types::*,
};
use crate::error::{AppError, AppResult};

const POLL: Duration = Duration::from_millis(10);
const LEVEL_INTERVAL: Duration = Duration::from_millis(50);
const WATCH_INTERVAL: Duration = Duration::from_secs(2);
/// Ring capacity: 2 s at 96 kHz mono.
const RING_CAPACITY: usize = 192_000;
const MAX_BACKOFF: Duration = Duration::from_secs(5);

pub type ChunkTap = Arc<dyn Fn(&AudioChunk) + Send + Sync>;

pub enum EngineEvent {
    Source(SourceStatus),
    Level(LevelEvent),
    Engine(EngineStatus),
    DevicesChanged,
}

pub type Emit = Arc<dyn Fn(EngineEvent) + Send + Sync>;

enum Cmd {
    Pause,
    Resume,
    Reopen,
    Stop,
}

struct Worker {
    kind: SourceKind,
    tx: mpsc::Sender<Cmd>,
    status: Arc<Mutex<SourceStatus>>,
    join: Option<JoinHandle<()>>,
}

struct Session {
    config: CaptureConfig,
    paused: bool,
    workers: Vec<Worker>,
    watcher_stop: Arc<AtomicBool>,
    watcher: Option<JoinHandle<()>>,
}

pub struct AudioEngine {
    backend: Arc<dyn AudioBackend>,
    emit: Emit,
    session: Mutex<Option<Session>>,
    taps: Arc<RwLock<Vec<(u64, ChunkTap)>>>,
    next_tap: AtomicU64,
}

impl AudioEngine {
    pub fn new(backend: Arc<dyn AudioBackend>, emit: Emit) -> Self {
        Self {
            backend,
            emit,
            session: Mutex::new(None),
            taps: Arc::default(),
            next_tap: AtomicU64::new(1),
        }
    }

    pub fn backend(&self) -> &Arc<dyn AudioBackend> {
        &self.backend
    }

    /// Register a consumer of every chunk (both sources). Returns an id for `remove_tap`.
    pub fn add_tap(&self, tap: ChunkTap) -> u64 {
        let id = self.next_tap.fetch_add(1, Ordering::Relaxed);
        self.taps.write().unwrap().push((id, tap));
        id
    }

    pub fn remove_tap(&self, id: u64) {
        self.taps.write().unwrap().retain(|(i, _)| *i != id);
    }

    pub fn status(&self) -> EngineStatus {
        let g = self.session.lock().unwrap();
        match g.as_ref() {
            None => EngineStatus {
                active: false,
                paused: false,
                config: None,
                sources: vec![],
            },
            Some(s) => EngineStatus {
                active: true,
                paused: s.paused,
                config: Some(s.config.clone()),
                sources: s.workers.iter().map(|w| w.status.lock().unwrap().clone()).collect(),
            },
        }
    }

    /// Start capturing. Waits (bounded) until each source is running or has
    /// failed, so the caller gets definite per-source statuses. A failing
    /// source does not prevent the other from running.
    pub fn start(&self, config: CaptureConfig) -> AppResult<EngineStatus> {
        config.validate()?;
        self.stop();
        let epoch = Instant::now();
        let epoch_wall_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        let mut workers = Vec::new();
        for &kind in config.mode.sources() {
            let (tx, rx) = mpsc::channel();
            let status = Arc::new(Mutex::new(SourceStatus {
                state: SourceState::Starting,
                ..SourceStatus::idle(kind)
            }));
            let ctx = WorkerCtx {
                kind,
                device_id: config.device_for(kind).map(str::to_owned),
                chunk_samples: config.chunk_samples(),
                epoch,
                epoch_wall_ms,
                backend: self.backend.clone(),
                emit: self.emit.clone(),
                taps: self.taps.clone(),
                status: status.clone(),
                rx,
            };
            let join = std::thread::Builder::new()
                .name(format!("audio-{}", kind.label().replace(' ', "-")))
                .spawn(move || ctx.run())
                .map_err(|e| AppError::Internal(format!("spawn audio worker: {e}")))?;
            workers.push(Worker {
                kind,
                tx,
                status,
                join: Some(join),
            });
        }

        let watcher_stop = Arc::new(AtomicBool::new(false));
        let watcher = self.spawn_watcher(&config, &workers, watcher_stop.clone());
        *self.session.lock().unwrap() = Some(Session {
            config,
            paused: false,
            workers,
            watcher_stop,
            watcher: Some(watcher),
        });

        // Wait up to 6 s for every source to settle.
        let deadline = Instant::now() + Duration::from_secs(6);
        while Instant::now() < deadline {
            let st = self.status();
            if st.sources.iter().all(|s| s.state != SourceState::Starting) {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let st = self.status();
        (self.emit)(EngineEvent::Engine(st.clone()));
        Ok(st)
    }

    pub fn stop(&self) {
        let Some(mut s) = self.session.lock().unwrap().take() else {
            return;
        };
        s.watcher_stop.store(true, Ordering::Relaxed);
        for w in &s.workers {
            let _ = w.tx.send(Cmd::Stop);
        }
        for w in &mut s.workers {
            if let Some(j) = w.join.take() {
                let _ = j.join();
            }
        }
        if let Some(j) = s.watcher.take() {
            let _ = j.join();
        }
        (self.emit)(EngineEvent::Engine(self.status()));
    }

    pub fn set_paused(&self, paused: bool) -> AppResult<EngineStatus> {
        {
            let mut g = self.session.lock().unwrap();
            let s = g
                .as_mut()
                .ok_or_else(|| AppError::InvalidInput("capture is not running".into()))?;
            s.paused = paused;
            for w in &s.workers {
                let _ = w.tx.send(if paused { Cmd::Pause } else { Cmd::Resume });
            }
        }
        std::thread::sleep(Duration::from_millis(50));
        let st = self.status();
        (self.emit)(EngineEvent::Engine(st.clone()));
        Ok(st)
    }

    fn spawn_watcher(&self, config: &CaptureConfig, workers: &[Worker], stop: Arc<AtomicBool>) -> JoinHandle<()> {
        let backend = self.backend.clone();
        let emit = self.emit.clone();
        let config = config.clone();
        let targets: Vec<(SourceKind, mpsc::Sender<Cmd>, Arc<Mutex<SourceStatus>>)> = workers
            .iter()
            .map(|w| (w.kind, w.tx.clone(), w.status.clone()))
            .collect();
        std::thread::Builder::new()
            .name("audio-device-watch".into())
            .spawn(move || {
                let mut last: Option<Vec<DeviceInfo>> = backend.list_devices().ok();
                let mut last_tick = Instant::now();
                while !stop.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(100));
                    if last_tick.elapsed() < WATCH_INTERVAL {
                        continue;
                    }
                    last_tick = Instant::now();
                    let Ok(now) = backend.list_devices() else {
                        continue;
                    };
                    if last.as_ref() != Some(&now) {
                        emit(EngineEvent::DevicesChanged);
                    }
                    for (kind, tx, status) in &targets {
                        let s = status.lock().unwrap().clone();
                        if !matches!(s.state, SourceState::Running | SourceState::Paused) {
                            continue;
                        }
                        let wanted = config.device_for(*kind);
                        let present = |id: &str| now.iter().any(|d| d.kind == *kind && d.id == id);
                        let reopen = match wanted {
                            // Selected device came back after we fell back to the default.
                            Some(id) if s.used_fallback => present(id),
                            // Selected device vanished without the stream noticing.
                            Some(id) => !present(id),
                            // Following the OS default and the default moved.
                            None => {
                                let def = backend.default_device_id(*kind);
                                def.is_some() && def != s.device_id
                            }
                        };
                        if reopen {
                            tracing::info!(source = kind.label(), "device change detected; reopening");
                            let _ = tx.send(Cmd::Reopen);
                        }
                    }
                    last = Some(now);
                }
            })
            .expect("spawn device watcher")
    }
}

impl Drop for AudioEngine {
    fn drop(&mut self) {
        self.stop();
    }
}

// ── Per-source worker ───────────────────────────────────────────────────────

struct WorkerCtx {
    kind: SourceKind,
    device_id: Option<String>,
    chunk_samples: usize,
    epoch: Instant,
    epoch_wall_ms: u64,
    backend: Arc<dyn AudioBackend>,
    emit: Emit,
    taps: Arc<RwLock<Vec<(u64, ChunkTap)>>>,
    status: Arc<Mutex<SourceStatus>>,
    rx: mpsc::Receiver<Cmd>,
}

enum Exit {
    Stop,
    Reopen,
    Fault(StreamFault),
}

impl WorkerCtx {
    fn update(&self, f: impl FnOnce(&mut SourceStatus)) {
        let snapshot = {
            let mut s = self.status.lock().unwrap();
            f(&mut s);
            s.clone()
        };
        (self.emit)(EngineEvent::Source(snapshot));
    }

    /// Sleep up to `d`, returning early with a command if one arrives.
    fn wait(&self, d: Duration) -> Option<Cmd> {
        self.rx.recv_timeout(d).ok()
    }

    fn run(self) {
        let mut paused = false;
        let mut backoff = Duration::from_millis(500);
        let mut seq = 0u64;
        let mut first_open = true;
        loop {
            self.update(|s| {
                if s.state != SourceState::Reconnecting {
                    s.state = SourceState::Starting;
                }
            });
            match self.open() {
                Ok((stream, cons, dropped, fault)) => {
                    backoff = Duration::from_millis(500);
                    if !first_open {
                        self.update(|s| s.reconnects += 1);
                    }
                    let exit = self.pump(stream, cons, dropped, fault, &mut paused, &mut seq, first_open);
                    first_open = false;
                    match exit {
                        Exit::Stop => break,
                        Exit::Reopen => continue,
                        Exit::Fault(StreamFault::PermissionDenied(msg)) => {
                            if self.blocked_on_permission(msg) {
                                break;
                            }
                        }
                        Exit::Fault(StreamFault::Disconnected(msg) | StreamFault::Other(msg)) => {
                            tracing::warn!(source = self.kind.label(), %msg, "stream fault; reconnecting");
                            self.update(|s| {
                                s.state = SourceState::Reconnecting;
                                s.error = Some(msg);
                            });
                            match self.wait(Duration::from_millis(300)) {
                                Some(Cmd::Stop) => break,
                                Some(Cmd::Pause) => paused = true,
                                Some(Cmd::Resume) => paused = false,
                                _ => {}
                            }
                        }
                    }
                }
                Err(AppError::Permission(msg)) => {
                    if self.blocked_on_permission(msg) {
                        break;
                    }
                }
                Err(e) => {
                    let msg = e.to_string();
                    tracing::warn!(source = self.kind.label(), %msg, "open failed; retrying in {:?}", backoff);
                    self.update(|s| {
                        s.state = if first_open {
                            SourceState::Error
                        } else {
                            SourceState::Reconnecting
                        };
                        s.error = Some(msg);
                    });
                    match self.wait(backoff) {
                        Some(Cmd::Stop) => break,
                        Some(Cmd::Pause) => paused = true,
                        Some(Cmd::Resume) => paused = false,
                        _ => {}
                    }
                    backoff = (backoff * 2).min(MAX_BACKOFF);
                }
            }
        }
        self.update(|s| {
            *s = SourceStatus {
                reconnects: s.reconnects,
                chunks_emitted: s.chunks_emitted,
                ..SourceStatus::idle(self.kind)
            }
        });
    }

    /// Permission problems need the user; park until told to retry or stop.
    /// Returns true when the worker should exit.
    fn blocked_on_permission(&self, msg: String) -> bool {
        self.update(|s| {
            s.state = SourceState::Error;
            s.permission_denied = true;
            s.error = Some(msg);
        });
        loop {
            match self.rx.recv() {
                Ok(Cmd::Reopen) => {
                    self.update(|s| s.permission_denied = false);
                    return false;
                }
                Ok(Cmd::Stop) | Err(_) => return true,
                Ok(_) => {}
            }
        }
    }

    #[allow(clippy::type_complexity)]
    fn open(
        &self,
    ) -> AppResult<(
        OpenedStream,
        rtrb::Consumer<f32>,
        Arc<AtomicU64>,
        Arc<Mutex<Option<StreamFault>>>,
    )> {
        let (mut prod, cons) = RingBuffer::<f32>::new(RING_CAPACITY);
        let dropped = Arc::new(AtomicU64::new(0));
        let fault: Arc<Mutex<Option<StreamFault>>> = Arc::default();
        let d = dropped.clone();
        let sink = Box::new(move |samples: &[f32]| {
            let mut lost = 0u64;
            for &s in samples {
                if prod.push(s).is_err() {
                    lost += 1;
                }
            }
            if lost > 0 {
                d.fetch_add(lost, Ordering::Relaxed);
            }
        });
        let f = fault.clone();
        let fault_sink = Arc::new(move |e: StreamFault| {
            let mut g = f.lock().unwrap();
            if g.is_none() {
                *g = Some(e);
            }
        });

        // Prefer the selected device; fall back to the OS default if it's gone.
        let wanted = self.device_id.as_deref();
        let present = match wanted {
            Some(id) => self
                .backend
                .list_devices()
                .map(|l| l.iter().any(|d| d.kind == self.kind && d.id == id))
                .unwrap_or(true),
            None => true,
        };
        let (target, fallback) = if present { (wanted, false) } else { (None, true) };
        if fallback {
            tracing::warn!(
                source = self.kind.label(),
                device = wanted,
                "selected device unavailable; using default"
            );
        }
        let stream = self.backend.open(self.kind, target, sink, fault_sink)?;
        self.update(|s| {
            s.device_id = stream.meta.device_id.clone();
            s.device_name = Some(stream.meta.device_name.clone());
            s.backend = Some(stream.meta.backend.clone());
            s.native_sample_rate = Some(stream.meta.sample_rate);
            s.native_channels = Some(stream.meta.channels);
            s.used_fallback = fallback;
            s.error = None;
            s.permission_denied = false;
        });
        tracing::info!(source = self.kind.label(), device = %stream.meta.device_name, backend = %stream.meta.backend,
            rate = stream.meta.sample_rate, "capture opened");
        Ok((stream, cons, dropped, fault))
    }

    #[allow(clippy::too_many_arguments)]
    fn pump(
        &self,
        mut stream: OpenedStream,
        mut cons: rtrb::Consumer<f32>,
        dropped: Arc<AtomicU64>,
        fault: Arc<Mutex<Option<StreamFault>>>,
        paused: &mut bool,
        seq: &mut u64,
        session_start: bool,
    ) -> Exit {
        let mut resampler = SincResampler::new(stream.meta.sample_rate, TARGET_SAMPLE_RATE);
        let mut chunker = Chunker::new(self.chunk_samples);
        let mut native = Vec::with_capacity(8192);
        let mut resampled = Vec::with_capacity(4096);
        let mut level_window: Vec<f32> = Vec::with_capacity(4096);
        let mut last_level = Instant::now();
        let mut last_dropped = 0u64;
        // Timeline anchor: (session time of first sample, samples since anchor).
        let mut anchor_us = 0u64;
        let mut since_anchor = 0u64;
        let mut need_anchor = true;
        let mut discontinuity = !session_start;

        if *paused {
            let _ = stream.handle.pause();
        }
        self.update(|s| {
            s.state = if *paused {
                SourceState::Paused
            } else {
                SourceState::Running
            }
        });

        loop {
            while let Ok(cmd) = self.rx.try_recv() {
                match cmd {
                    Cmd::Stop => return Exit::Stop,
                    Cmd::Reopen => return Exit::Reopen,
                    Cmd::Pause if !*paused => {
                        *paused = true;
                        let _ = stream.handle.pause();
                        chunker.reset(); // a partial chunk would straddle the gap
                        self.update(|s| s.state = SourceState::Paused);
                    }
                    Cmd::Resume if *paused => {
                        *paused = false;
                        while cons.pop().is_ok() {} // discard anything buffered while paused
                        if let Err(e) = stream.handle.resume() {
                            return Exit::Fault(StreamFault::Other(e.to_string()));
                        }
                        need_anchor = true;
                        discontinuity = true;
                        self.update(|s| s.state = SourceState::Running);
                    }
                    _ => {}
                }
            }
            if let Some(f) = fault.lock().unwrap().take() {
                return Exit::Fault(f);
            }

            native.clear();
            while let Ok(s) = cons.pop() {
                native.push(s);
            }
            if *paused {
                std::thread::sleep(POLL);
                continue;
            }

            let total_dropped = dropped.load(Ordering::Relaxed);
            if total_dropped != last_dropped {
                last_dropped = total_dropped;
                need_anchor = true; // samples are missing: re-anchor the timeline
                discontinuity = true;
                self.update(|s| s.dropped_samples = total_dropped);
            }

            if !native.is_empty() {
                if need_anchor {
                    let buffered_us = native.len() as u64 * 1_000_000 / stream.meta.sample_rate as u64;
                    anchor_us = (self.epoch.elapsed().as_micros() as u64).saturating_sub(buffered_us);
                    since_anchor = 0;
                    resampler.reset();
                    chunker.reset();
                    need_anchor = false;
                }
                resampled.clear();
                resampler.process(&native, &mut resampled);
                level_window.extend_from_slice(&resampled);
                let taps = self.taps.read().unwrap();
                let mut emitted = 0u64;
                chunker.push(&resampled, |samples| {
                    let start_us = anchor_us + since_anchor * 1_000_000 / TARGET_SAMPLE_RATE as u64;
                    since_anchor += samples.len() as u64;
                    let chunk = AudioChunk {
                        source: self.kind,
                        seq: *seq,
                        start_us,
                        wall_clock_ms: self.epoch_wall_ms + start_us / 1000,
                        sample_rate: TARGET_SAMPLE_RATE,
                        discontinuity: std::mem::take(&mut discontinuity),
                        samples,
                    };
                    *seq += 1;
                    emitted += 1;
                    for (_, tap) in taps.iter() {
                        tap(&chunk);
                    }
                });
                drop(taps);
                if emitted > 0 {
                    let mut s = self.status.lock().unwrap();
                    s.chunks_emitted += emitted;
                }
            }

            if last_level.elapsed() >= LEVEL_INTERVAL {
                let l = compute_levels(&level_window);
                (self.emit)(EngineEvent::Level(LevelEvent {
                    source: self.kind,
                    rms_dbfs: l.rms_dbfs,
                    peak_dbfs: l.peak_dbfs,
                    clipping: l.clipping,
                }));
                level_window.clear();
                last_level = Instant::now();
            }
            std::thread::sleep(POLL);
        }
    }
}

/// Collect chunks from the running engine for `duration` (used by self-tests).
pub fn record(engine: &AudioEngine, kinds: &[SourceKind], duration: Duration) -> HashMap<SourceKind, Vec<AudioChunk>> {
    let store: Arc<Mutex<HashMap<SourceKind, Vec<AudioChunk>>>> = Arc::default();
    let wanted: Vec<SourceKind> = kinds.to_vec();
    let s = store.clone();
    let id = engine.add_tap(Arc::new(move |c: &AudioChunk| {
        if wanted.contains(&c.source) {
            s.lock().unwrap().entry(c.source).or_default().push(c.clone());
        }
    }));
    std::thread::sleep(duration);
    engine.remove_tap(id);
    std::mem::take(&mut *store.lock().unwrap())
}

#[cfg(test)]
mod tests {
    //! Engine tests against a synthetic adapter (no hardware).
    use super::*;
    use crate::audio::backend::{FaultSink, SampleSink, StreamHandle, StreamMeta};

    struct FakeHandle(Arc<AtomicBool>);
    impl StreamHandle for FakeHandle {
        fn pause(&mut self) -> AppResult<()> {
            self.0.store(true, Ordering::Relaxed);
            Ok(())
        }
        fn resume(&mut self) -> AppResult<()> {
            self.0.store(false, Ordering::Relaxed);
            Ok(())
        }
    }

    /// Generates a tone per source at a configurable native rate in real time.
    #[derive(Default)]
    struct FakeBackend {
        faults: Mutex<HashMap<SourceKind, FaultSink>>,
        deny_system: AtomicBool,
        opens: AtomicU64,
    }

    impl AudioBackend for FakeBackend {
        fn host_name(&self) -> String {
            "fake".into()
        }
        fn list_devices(&self) -> AppResult<Vec<DeviceInfo>> {
            Ok(vec![
                DeviceInfo {
                    id: "mic-1".into(),
                    name: "Mic".into(),
                    kind: SourceKind::Mic,
                    is_default: true,
                    backend: "fake".into(),
                },
                DeviceInfo {
                    id: "out-1".into(),
                    name: "Out".into(),
                    kind: SourceKind::System,
                    is_default: true,
                    backend: "fake".into(),
                },
            ])
        }
        fn default_device_id(&self, kind: SourceKind) -> Option<String> {
            Some(if kind == SourceKind::Mic { "mic-1" } else { "out-1" }.into())
        }
        fn system_audio_support(&self) -> SystemAudioSupport {
            SystemAudioSupport {
                available: true,
                backend: None,
                reason: None,
                troubleshooting: vec![],
            }
        }
        fn permissions(&self) -> PermissionReport {
            PermissionReport {
                microphone: PermissionState::Granted,
                system_audio: PermissionState::Granted,
                restart_required: false,
            }
        }
        fn request_permission(&self, _: SourceKind) -> PermissionState {
            PermissionState::Granted
        }
        fn privacy_settings_url(&self, _: SourceKind) -> Option<&'static str> {
            None
        }
        fn open(
            &self,
            kind: SourceKind,
            id: Option<&str>,
            mut sink: SampleSink,
            fault: FaultSink,
        ) -> AppResult<OpenedStream> {
            if kind == SourceKind::System && self.deny_system.load(Ordering::Relaxed) {
                return Err(AppError::Permission("denied".into()));
            }
            self.opens.fetch_add(1, Ordering::Relaxed);
            self.faults.lock().unwrap().insert(kind, fault);
            let rate = if kind == SourceKind::Mic { 48_000 } else { 44_100 };
            let freq = if kind == SourceKind::Mic { 440.0 } else { 880.0 };
            let paused = Arc::new(AtomicBool::new(false));
            let p = paused.clone();
            std::thread::spawn(move || {
                let mut n = 0u64;
                let block = rate as usize / 100; // 10 ms
                let mut buf = vec![0f32; block];
                let start = Instant::now();
                loop {
                    for (i, s) in buf.iter_mut().enumerate() {
                        *s = 0.3 * (2.0 * std::f32::consts::PI * freq * (n + i as u64) as f32 / rate as f32).sin();
                    }
                    n += block as u64;
                    if !p.load(Ordering::Relaxed) {
                        sink(&buf);
                    }
                    let target = Duration::from_micros(n * 1_000_000 / rate as u64);
                    if let Some(d) = target.checked_sub(start.elapsed()) {
                        std::thread::sleep(d);
                    }
                    if Arc::strong_count(&p) == 1 {
                        break; // handle dropped
                    }
                }
            });
            Ok(OpenedStream {
                handle: Box::new(FakeHandle(paused)),
                meta: StreamMeta {
                    device_id: id
                        .map(str::to_owned)
                        .or(Some(if kind == SourceKind::Mic { "mic-1" } else { "out-1" }.into())),
                    device_name: "fake".into(),
                    backend: "fake".into(),
                    sample_rate: rate,
                    channels: 1,
                },
            })
        }
    }

    fn engine(b: Arc<FakeBackend>) -> AudioEngine {
        AudioEngine::new(b, Arc::new(|_| {}))
    }

    fn cfg(mode: CaptureMode) -> CaptureConfig {
        CaptureConfig {
            mode,
            mic_device_id: None,
            system_device_id: None,
            chunk_ms: 100,
        }
    }

    #[test]
    fn both_sources_produce_separate_16k_pcm16_chunks_on_one_clock() {
        let e = engine(Arc::default());
        let st = e.start(cfg(CaptureMode::Both)).unwrap();
        assert!(st.sources.iter().all(|s| s.state == SourceState::Running), "{st:?}");
        let rec = record(&e, &[SourceKind::Mic, SourceKind::System], Duration::from_millis(700));
        e.stop();
        for kind in [SourceKind::Mic, SourceKind::System] {
            let chunks = &rec[&kind];
            assert!(chunks.len() >= 4, "{kind:?}: {}", chunks.len());
            for w in chunks.windows(2) {
                assert_eq!(w[1].seq, w[0].seq + 1);
                assert_eq!(w[1].start_us, w[0].start_us + 100_000, "contiguous 100 ms chunks");
                assert!(!w[1].discontinuity);
            }
            for c in chunks {
                assert_eq!(c.source, kind);
                assert_eq!(c.sample_rate, 16_000);
                assert_eq!(c.samples.len(), 1600);
            }
        }
        // Each source keeps its own signal (no mixing): 440 Hz vs 880 Hz.
        let f = |c: &AudioChunk| {
            c.samples
                .iter()
                .map(|&s| crate::audio::dsp::i16_to_f32(s))
                .collect::<Vec<_>>()
        };
        let mic = f(rec[&SourceKind::Mic].last().unwrap());
        let sys = f(rec[&SourceKind::System].last().unwrap());
        assert!(crate::audio::dsp::tone_power_ratio(&mic, 16_000, 440.0) > 0.9);
        assert!(crate::audio::dsp::tone_power_ratio(&sys, 16_000, 880.0) > 0.9);
        assert!(crate::audio::dsp::tone_power_ratio(&mic, 16_000, 880.0) < 0.05);
        // Shared session clock: both sources start within ~50 ms of each other.
        let d = rec[&SourceKind::Mic][0].start_us as i64 - rec[&SourceKind::System][0].start_us as i64;
        assert!(d.abs() < 150_000, "clock skew {d} µs");
    }

    #[test]
    fn pause_stops_chunks_and_resume_marks_discontinuity() {
        let e = engine(Arc::default());
        e.start(cfg(CaptureMode::Mic)).unwrap();
        std::thread::sleep(Duration::from_millis(300));
        assert!(e.set_paused(true).unwrap().sources[0].state == SourceState::Paused);
        let during = record(&e, &[SourceKind::Mic], Duration::from_millis(300));
        assert!(during.get(&SourceKind::Mic).is_none_or(|c| c.is_empty()));
        e.set_paused(false).unwrap();
        let after = record(&e, &[SourceKind::Mic], Duration::from_millis(400));
        e.stop();
        let first = &after[&SourceKind::Mic][0];
        assert!(first.discontinuity, "first chunk after resume flags the gap");
    }

    #[test]
    fn disconnect_triggers_automatic_reconnect() {
        let b: Arc<FakeBackend> = Arc::default();
        let e = engine(b.clone());
        e.start(cfg(CaptureMode::Mic)).unwrap();
        std::thread::sleep(Duration::from_millis(200));
        let fault = b.faults.lock().unwrap()[&SourceKind::Mic].clone();
        fault(StreamFault::Disconnected("unplugged".into()));
        std::thread::sleep(Duration::from_millis(800));
        let st = e.status();
        e.stop();
        assert_eq!(st.sources[0].state, SourceState::Running);
        assert_eq!(st.sources[0].reconnects, 1);
        assert_eq!(b.opens.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn permission_denial_is_isolated_to_its_source() {
        let b: Arc<FakeBackend> = Arc::default();
        b.deny_system.store(true, Ordering::Relaxed);
        let e = engine(b);
        let st = e.start(cfg(CaptureMode::Both)).unwrap();
        e.stop();
        let mic = st.sources.iter().find(|s| s.kind == SourceKind::Mic).unwrap();
        let sys = st.sources.iter().find(|s| s.kind == SourceKind::System).unwrap();
        assert_eq!(mic.state, SourceState::Running);
        assert_eq!(sys.state, SourceState::Error);
        assert!(sys.permission_denied);
    }

    #[test]
    fn missing_selected_device_falls_back_to_default() {
        let e = engine(Arc::default());
        let st = e
            .start(CaptureConfig {
                mic_device_id: Some("gone".into()),
                ..cfg(CaptureMode::Mic)
            })
            .unwrap();
        e.stop();
        assert_eq!(st.sources[0].state, SourceState::Running);
        assert!(st.sources[0].used_fallback);
    }
}

#[cfg(test)]
mod hardware {
    //! Real-device smoke test: `cargo test --lib -- --ignored hardware --nocapture`.
    use super::*;

    #[test]
    #[ignore]
    fn hardware_capture_both_sources() {
        let backend = crate::audio::platform::platform_backend();
        println!("host: {}", backend.host_name());
        for d in backend.list_devices().unwrap() {
            println!(
                "  {:?} {:<40} default={} [{}] {}",
                d.kind, d.name, d.is_default, d.backend, d.id
            );
        }
        println!("permissions: {:?}", backend.permissions());
        println!("system support: {:?}", backend.system_audio_support());
        let e = AudioEngine::new(backend, Arc::new(|_| {}));
        let st = e
            .start(CaptureConfig {
                mode: CaptureMode::Both,
                mic_device_id: None,
                system_device_id: None,
                chunk_ms: 100,
            })
            .unwrap();
        for s in &st.sources {
            println!(
                "{:?}: {:?} {:?} {:?}Hz err={:?}",
                s.kind, s.state, s.device_name, s.native_sample_rate, s.error
            );
        }
        let rec = record(&e, &[SourceKind::Mic, SourceKind::System], Duration::from_secs(2));
        e.stop();
        for (k, chunks) in &rec {
            let all: Vec<f32> = chunks
                .iter()
                .flat_map(|c| c.samples.iter().map(|&s| crate::audio::dsp::i16_to_f32(s)))
                .collect();
            let l = crate::audio::dsp::compute_levels(&all);
            println!(
                "{k:?}: {} chunks, {} samples @16k, rms {:.1} dBFS peak {:.1} dBFS",
                chunks.len(),
                all.len(),
                l.rms_dbfs,
                l.peak_dbfs
            );
            assert!(chunks.iter().all(|c| c.sample_rate == 16_000));
        }
        assert!(
            rec.get(&SourceKind::Mic).is_some_and(|c| c.len() >= 15),
            "mic produced chunks"
        );
    }

    /// End-to-end loopback check: plays a tone on the default output and
    /// expects the system-audio source to hear it.
    /// `cargo test --lib -- --ignored hardware_system_loopback --nocapture`
    #[test]
    #[ignore]
    fn hardware_system_loopback_detects_tone() {
        let backend = crate::audio::platform::platform_backend();
        println!("host: {}", backend.host_name());
        for d in backend.list_devices().unwrap() {
            println!(
                "  {:?} {:<40} default={} [{}] {}",
                d.kind, d.name, d.is_default, d.backend, d.id
            );
        }
        let e = AudioEngine::new(backend, Arc::new(|_| {}));
        let st = e
            .start(CaptureConfig {
                mode: CaptureMode::System,
                mic_device_id: None,
                system_device_id: None,
                chunk_ms: 100,
            })
            .unwrap();
        println!("{:?}", st.sources);
        let r = crate::audio::selftest::test_system_audio(&e).unwrap();
        e.stop();
        println!("{r:?}");
        assert!(r.detected, "{}", r.message);
    }
}
