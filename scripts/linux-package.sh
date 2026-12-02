#!/usr/bin/env bash
# Build the Linux installers (.deb, .rpm, AppImage) in Ubuntu 22.04, the oldest
# supported glibc (2.35), so the binaries also run on newer distributions.
# Builds for the Docker host's architecture (arm64 on Apple Silicon, x86_64 on CI).
#
#   scripts/linux-package.sh            → qa-out/linux-<arch>/
set -euo pipefail
cd "$(dirname "$0")/.."
ARCH=$(docker version --format '{{.Server.Arch}}')
OUT="qa-out/linux-$ARCH"
mkdir -p "$OUT"
docker run --rm \
  -v "$PWD":/src:ro \
  -v "$PWD/$OUT":/out \
  -v ic-pkg-cargo:/root/.cargo/registry \
  -v ic-pkg-target:/work/src-tauri/target \
  -v ic-pkg-pip:/root/.cache/pip \
  -v ic-pkg-npm:/root/.npm \
  -e APPIMAGE_EXTRACT_AND_RUN=1 \
  ubuntu:22.04 bash -euo pipefail -c '
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends ca-certificates curl gnupg software-properties-common \
      build-essential pkg-config file xz-utils git libwebkit2gtk-4.1-dev libayatana-appindicator3-dev librsvg2-dev \
      libssl-dev libasound2-dev libdbus-1-dev patchelf clang libclang-dev >/dev/null
    add-apt-repository -y ppa:deadsnakes/ppa >/dev/null 2>&1 && apt-get update -qq
    apt-get install -y -qq --no-install-recommends python3.11 python3.11-venv python3.11-dev >/dev/null
    curl -fsSL https://deb.nodesource.com/setup_20.x | bash - >/dev/null && apt-get install -y -qq nodejs >/dev/null
    command -v cargo >/dev/null || { curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null; }
    . "$HOME/.cargo/env"
    mkdir -p /work && cd /src
    # Copy sources only (host node_modules / venv / builds are for another OS).
    tar --exclude=./node_modules --exclude=./backend/.venv --exclude=./backend/build --exclude=./dist \
        --exclude=./src-tauri/target --exclude=./src-tauri/target-linux --exclude=./src-tauri/resources/backend/ic-backend \
        --exclude=./qa-out --exclude=./backend/.pytest_cache -cf - . | tar -xf - -C /work
    cd /work
    npm ci --no-audit --no-fund
    PYTHON=python3.11 node scripts/backend.mjs setup >/dev/null
    npx tauri build 2>&1 | tail -25
    find src-tauri/target/release/bundle \( -name "*.deb" -o -name "*.rpm" -o -name "*.AppImage" \) -exec cp -v {} /out/ \;
  '
ls -la "$OUT"
