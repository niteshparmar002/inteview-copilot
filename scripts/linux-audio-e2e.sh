#!/usr/bin/env bash
# Real-audio-server tests in a container: starts headless PipeWire (then
# PulseAudio) with virtual devices and verifies mic capture + system-audio
# loopback end to end.
# Usage: scripts/linux-audio-e2e.sh [pipewire|pulseaudio] [cargo features, e.g. native-pipewire]
set -euo pipefail
cd "$(dirname "$0")/.."
SERVER="${1:-pipewire}"
FEATURES="${2:-}"
docker run --rm \
  -v "$PWD":/work -w /work/src-tauri \
  -v ic-linux-cargo:/usr/local/cargo/registry \
  -v ic-linux-target:/work/src-tauri/target-linux \
  -e CARGO_TARGET_DIR=/work/src-tauri/target-linux -e SERVER="$SERVER" -e FEATURES="$FEATURES" \
  rust:1.96-bookworm bash -euo pipefail -c '
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
      pkg-config clang libclang-dev libpipewire-0.3-dev libspa-0.2-dev libasound2-dev \
      libwebkit2gtk-4.1-dev libayatana-appindicator3-dev librsvg2-dev libssl-dev libdbus-1-dev \
      dbus pipewire pipewire-pulse wireplumber pulseaudio pulseaudio-utils >/dev/null
    export XDG_RUNTIME_DIR=/tmp/xdg && mkdir -p -m 700 $XDG_RUNTIME_DIR
    dbus-daemon --session --fork --address=unix:path=$XDG_RUNTIME_DIR/bus
    export DBUS_SESSION_BUS_ADDRESS=unix:path=$XDG_RUNTIME_DIR/bus
    if [ "$SERVER" = pipewire ]; then
      pipewire >/tmp/pw.log 2>&1 & sleep 1
      wireplumber >/tmp/wp.log 2>&1 & pipewire-pulse >/tmp/pwp.log 2>&1 & sleep 2
    else
      pulseaudio --daemonize=yes --exit-idle-time=-1 --disallow-exit -n \
        --load="module-native-protocol-unix" --load="module-always-sink" 2>/tmp/pa.log; sleep 1
    fi
    pactl load-module module-null-sink sink_name=speakers sink_properties=device.description=Speakers >/dev/null
    pactl load-module module-null-sink sink_name=micsrc sink_properties=device.description=MicFeed >/dev/null
    pactl load-module module-remap-source master=micsrc.monitor source_name=vmic source_properties=device.description=VirtualMic >/dev/null
    pactl set-default-sink speakers && pactl set-default-source vmic
    # Feed a 440 Hz tone into the virtual microphone for the whole run.
    perl -e '"'"'binmode STDOUT; for($i=0;$i<48000*120;$i++){print pack("s<", int(6000*sin(2*3.14159265*440*$i/48000)))}'"'"' \
      | pacat --playback --device=micsrc --format=s16le --rate=48000 --channels=1 --raw &
    sleep 1
    echo "== server: $(pactl info | grep "Server Name")"
    echo "== features: ${FEATURES:-default}"
    cargo test --lib ${FEATURES:+--features $FEATURES} -- --ignored hardware --nocapture --test-threads=1 2>&1 | grep -vE "^\s+(Compiling|Running|Finished)"
  '
