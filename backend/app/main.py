"""Sidecar entry point, launched and supervised by the Tauri shell.

Protocol with the parent process:
* env  IC_DATA_DIR  — OS app-data directory (required)
       IC_TOKEN     — per-launch bearer token (required)
       IC_LEGACY_SETTINGS — optional Phase-1 settings.json to import once
* stdout: exactly one JSON line `{"event":"ready","port":N}` once listening.
* stdin : JSON lines from the parent, e.g. {"type":"secret","provider":"openai","value":"..."}.
          EOF on stdin means the parent died → exit immediately (no orphans).
* stderr: logs.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import sys
import threading
from pathlib import Path

import uvicorn

from .api import Context, create_app
from .contexts import ContextRepo
from .db import Database, MigrationError, NewerSchemaError
from .live import LiveManager
from .ai import ProviderManager
from .mock import MockEngine
from .pipeline.status import PipelineStatus
from .resume.service import ResumeContextService
from .stt.engine import WhisperEngine
from .stt.service import TranscriptionService
from .events import EventHub
from .secrets import SecretVault
from .sessions import SessionRepo
from .settings import SettingsRepo

log = logging.getLogger("ic")


def build_context(data_dir: Path, token: str, legacy: Path | None = None, *, whisper_loader=None, llm_transport=None) -> Context:
    db = Database(data_dir)
    settings = SettingsRepo(db)
    if legacy:
        settings.import_legacy_json(legacy)
    ctx = Context(
        token=token,
        data_dir=data_dir,
        db=db,
        settings=settings,
        sessions=SessionRepo(db),
        vault=SecretVault(),
        hub=EventHub(),
    )
    ctx.contexts = ContextRepo(db)
    ctx.llm = ProviderManager(settings, ctx.vault, transport=llm_transport)

    def on_stt_status(status: dict) -> None:  # called from the whisper thread
        loop = ctx.loop
        if loop and not loop.is_closed():
            loop.call_soon_threadsafe(lambda: loop.create_task(ctx.hub.publish("stt.status", status)))

    async def route(evt: dict) -> None:
        if evt["type"].startswith("transcript.") and ctx.live.active:
            evt = await ctx.live.on_transcript(evt)
        await ctx.hub.publish(evt["type"], evt["data"])

    def emit(evt: dict) -> None:  # runs on the event loop
        ctx.loop = asyncio.get_running_loop()
        ctx.loop.create_task(route(evt))

    ctx.pipeline = PipelineStatus(ctx.hub.publish)
    ctx.whisper = WhisperEngine(data_dir / "models", on_status=on_stt_status, loader=whisper_loader)
    ctx.stt = TranscriptionService(ctx.whisper, settings, emit, status=ctx.pipeline)
    ctx.live = LiveManager(db, settings, ctx.contexts, ctx.llm, ctx.stt, ctx.hub.publish, status=ctx.pipeline)
    ctx.mock = MockEngine(db, settings, ctx.contexts, ctx.llm)
    ctx.resume = ResumeContextService(ctx.contexts, ctx.llm)
    return ctx


def handle_control(line: str, ctx: Context) -> None:
    try:
        msg = json.loads(line)
    except json.JSONDecodeError:
        log.warning("ignoring malformed control message")
        return
    if msg.get("type") == "secret" and isinstance(msg.get("provider"), str):
        ctx.vault.set(msg["provider"], msg.get("value"))
        log.info("secret %s for provider %s", "set" if msg.get("value") else "cleared", msg["provider"])
    else:
        log.warning("unknown control message type %r", msg.get("type"))


def _watch_stdin(ctx: Context) -> None:
    for line in sys.stdin:
        if line.strip():
            handle_control(line, ctx)
    log.info("parent closed stdin; exiting")
    os._exit(0)


def main() -> None:
    logging.basicConfig(level=os.environ.get("IC_LOG_LEVEL", "INFO"), stream=sys.stderr,
                        format="%(levelname)s %(name)s: %(message)s")
    data_dir = Path(os.environ["IC_DATA_DIR"])
    token = os.environ["IC_TOKEN"]
    legacy = os.environ.get("IC_LEGACY_SETTINGS")
    try:
        ctx = build_context(data_dir, token, Path(legacy) if legacy else None)
    except (MigrationError, NewerSchemaError) as e:
        # One readable line: the desktop shell shows the last stderr lines to the user.
        print(f"ERROR {e}", file=sys.stderr, flush=True)
        sys.exit(3)
    app = create_app(ctx)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))  # loopback only; OS picks a free port (no race)
    port = sock.getsockname()[1]

    # Explicit protocol choices keep PyInstaller's import analysis deterministic.
    config = uvicorn.Config(app, log_level="warning", access_log=False, http="h11", ws="websockets-sansio",
                            loop="asyncio", lifespan="off")
    server = uvicorn.Server(config)

    async def run() -> None:
        ctx.loop = asyncio.get_running_loop()
        serve = asyncio.create_task(server.serve(sockets=[sock]))
        while not server.started:
            if serve.done():
                await serve  # surface startup errors
                return
            await asyncio.sleep(0.01)
        print(json.dumps({"event": "ready", "port": port}), flush=True)
        await serve

    threading.Thread(target=_watch_stdin, args=(ctx,), daemon=True, name="stdin-control").start()
    try:
        asyncio.run(run())
    finally:
        ctx.db.close()


if __name__ == "__main__":
    main()
