#!/usr/bin/env bash
# Build, lint and test the Rust shell inside a Linux container (PipeWire +
# PulseAudio + ALSA dev libraries). Usage: scripts/linux-check.sh
set -euo pipefail
cd "$(dirname "$0")/.."
docker run --rm \
  -v "$PWD":/work -w /work/src-tauri \
  -v ic-linux-cargo:/usr/local/cargo/registry \
  -v ic-linux-target:/work/src-tauri/target-linux \
  -e CARGO_TARGET_DIR=/work/src-tauri/target-linux \
  rust:1.96-bookworm bash -euo pipefail -c '
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
      pkg-config clang libclang-dev libpipewire-0.3-dev libspa-0.2-dev libasound2-dev \
      libwebkit2gtk-4.1-dev libayatana-appindicator3-dev librsvg2-dev libssl-dev libdbus-1-dev >/dev/null
    rustup component add clippy >/dev/null 2>&1
    echo "== default build (PulseAudio protocol + ALSA)"
    cargo clippy --all-targets -- -D warnings
    cargo test
    echo "== native PipeWire build"
    cargo clippy --all-targets --features native-pipewire -- -D warnings
    cargo test --features native-pipewire
  '
