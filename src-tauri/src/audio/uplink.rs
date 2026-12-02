//! Streams captured chunks to the local Python backend (`/ws/audio`) for
//! transcription. Loopback only, authenticated with the per-launch token.
//!
//! The engine tap never blocks: frames go into a bounded queue and are
//! dropped (and counted) if the backend can't keep up or isn't running.

use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError},
    },
    time::Duration,
};

use tungstenite::Message;

use super::engine::{AudioEngine, ChunkTap};
use crate::sidecar::{Backend, BackendState};

const QUEUE: usize = 512; // ~51 s of 100 ms chunks

#[derive(Default)]
pub struct UplinkStats {
    pub sent: AtomicU64,
    pub dropped: AtomicU64,
}

pub fn audio_url(ws_url: &str, token: &str) -> String {
    format!("{ws_url}/audio?token={token}")
}

/// Wire the engine to the backend. Returns live counters.
pub fn start(engine: &AudioEngine, backend: Backend) -> Arc<UplinkStats> {
    let (tap, rx, stats) = channel();
    engine.add_tap(tap);
    let s = stats.clone();
    std::thread::Builder::new()
        .name("audio-uplink".into())
        .spawn(move || {
            run(rx, &s, move || {
                let info = backend.info();
                match (info.state, info.ws_url, info.token) {
                    (BackendState::Ready, Some(ws), Some(token)) => Some(audio_url(&ws, &token)),
                    _ => None,
                }
            })
        })
        .expect("spawn audio uplink");
    stats
}

fn channel() -> (ChunkTap, Receiver<Vec<u8>>, Arc<UplinkStats>) {
    let stats = Arc::new(UplinkStats::default());
    let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(QUEUE);
    let s = stats.clone();
    let tap: ChunkTap = Arc::new(move |chunk| {
        if tx.try_send(chunk.encode()).is_err() {
            s.dropped.fetch_add(1, Ordering::Relaxed);
        }
    });
    (tap, rx, stats)
}

/// Connect to whatever URL `target()` currently yields, forward frames, and
/// reconnect when the target changes (backend restarted) or the socket fails.
fn run(rx: Receiver<Vec<u8>>, stats: &UplinkStats, target: impl Fn() -> Option<String>) {
    loop {
        let Some(url) = target() else {
            // Backend not up: discard queued audio, try again shortly.
            while rx.try_recv().is_ok() {
                stats.dropped.fetch_add(1, Ordering::Relaxed);
            }
            match rx.recv_timeout(Duration::from_millis(300)) {
                Ok(_) => {
                    stats.dropped.fetch_add(1, Ordering::Relaxed);
                }
                Err(RecvTimeoutError::Disconnected) => return,
                Err(RecvTimeoutError::Timeout) => {}
            }
            continue;
        };
        let mut socket = match tungstenite::connect(url.as_str()) {
            Ok((sock, _)) => sock,
            Err(e) => {
                tracing::debug!(error = %e, "audio uplink connect failed");
                std::thread::sleep(Duration::from_millis(500));
                continue;
            }
        };
        tracing::info!("audio uplink connected");
        loop {
            match rx.recv_timeout(Duration::from_secs(1)) {
                Ok(frame) => {
                    if let Err(e) = socket.send(Message::binary(frame)) {
                        tracing::warn!(error = %e, "audio uplink send failed; reconnecting");
                        break;
                    }
                    stats.sent.fetch_add(1, Ordering::Relaxed);
                }
                Err(RecvTimeoutError::Timeout) => {
                    if target().as_deref() != Some(url.as_str()) {
                        break; // backend restarted on a new port/token
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    let _ = socket.close(None);
                    return;
                }
            }
        }
        let _ = socket.close(None);
    }
}

#[cfg(test)]
mod tests {
    use std::{
        net::TcpListener,
        sync::{Arc, Mutex},
        time::Instant,
    };

    use super::*;
    use crate::audio::types::{AudioChunk, SourceKind};

    #[test]
    fn builds_authenticated_url() {
        assert_eq!(
            audio_url("ws://127.0.0.1:5000/ws", "abc"),
            "ws://127.0.0.1:5000/ws/audio?token=abc"
        );
    }

    fn chunk(seq: u64) -> AudioChunk {
        AudioChunk {
            source: if seq.is_multiple_of(2) {
                SourceKind::Mic
            } else {
                SourceKind::System
            },
            seq,
            start_us: seq * 100_000,
            wall_clock_ms: 0,
            sample_rate: 16_000,
            discontinuity: false,
            samples: vec![seq as i16; 1600],
        }
    }

    /// Real WebSocket server: frames arrive intact and in order; a backend
    /// "restart" (new URL) is followed by a reconnect.
    #[test]
    fn streams_frames_and_follows_backend_restarts() {
        let received: Arc<Mutex<Vec<(u16, AudioChunk)>>> = Arc::default();
        let mut ports = vec![];
        for _ in 0..2 {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            ports.push(port);
            let rec = received.clone();
            std::thread::spawn(move || {
                for stream in listener.incoming().flatten() {
                    let mut ws = tungstenite::accept(stream).unwrap();
                    while let Ok(msg) = ws.read() {
                        if let Message::Binary(b) = msg {
                            rec.lock().unwrap().push((port, AudioChunk::decode(&b).unwrap()));
                        }
                    }
                }
            });
        }
        let current = Arc::new(Mutex::new(Some(format!(
            "ws://127.0.0.1:{}/ws/audio?token=t",
            ports[0]
        ))));
        let (tap, rx, stats) = channel();
        let (cur, st) = (current.clone(), stats.clone());
        let worker = std::thread::spawn(move || run(rx, &st, move || cur.lock().unwrap().clone()));

        let wait = |n: usize| {
            let t = Instant::now();
            while received.lock().unwrap().len() < n && t.elapsed() < Duration::from_secs(5) {
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        for seq in 0..5 {
            tap(&chunk(seq));
        }
        wait(5);
        *current.lock().unwrap() = Some(format!("ws://127.0.0.1:{}/ws/audio?token=t2", ports[1]));
        std::thread::sleep(Duration::from_millis(1300)); // uplink notices the new target
        for seq in 5..8 {
            tap(&chunk(seq));
        }
        wait(8);
        drop(tap);
        worker.join().unwrap();

        let got = received.lock().unwrap();
        let seqs: Vec<u64> = got.iter().map(|(_, c)| c.seq).collect();
        assert_eq!(seqs, (0..8).collect::<Vec<_>>());
        assert!(got[..5].iter().all(|(p, _)| *p == ports[0]));
        assert!(got[5..].iter().all(|(p, _)| *p == ports[1]));
        assert_eq!(got[3].1.source, SourceKind::System);
        assert_eq!(got[3].1.samples.len(), 1600);
        assert_eq!(stats.sent.load(Ordering::Relaxed), 8);
    }
}
