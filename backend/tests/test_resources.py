"""Low-memory QA: memory detection on each platform, and refusing or warning
before a speech model that can't fit gets the backend killed by the OS."""

import numpy as np
import pytest

from app.stt import resources
from app.stt.engine import ModelLoadError, WhisperEngine
from app.stt.resources import Memory, fit, largest_fitting

MEMINFO = "MemTotal:       16384000 kB\nMemFree:         1000000 kB\nMemAvailable:    8192000 kB\n"


def tree(tmp_path, files: dict[str, str]):
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return tmp_path


def test_linux_meminfo_without_limits(tmp_path):
    m = resources._linux(tree(tmp_path, {"proc/meminfo": MEMINFO, "sys/fs/cgroup/memory.max": "max\n"}))
    assert (m.total_mb, m.available_mb, m.source) == (16000, 8000, "meminfo")


def test_linux_cgroup_v2_limit_wins(tmp_path):
    root = tree(tmp_path, {"proc/meminfo": MEMINFO, "sys/fs/cgroup/memory.max": str(1024 * 2**20),
                           "sys/fs/cgroup/memory.current": str(300 * 2**20)})
    m = resources._linux(root)
    assert (m.total_mb, m.available_mb, m.source) == (1024, 724, "cgroup")


def test_linux_cgroup_v1_and_unlimited(tmp_path):
    root = tree(tmp_path, {"proc/meminfo": MEMINFO, "sys/fs/cgroup/memory/memory.limit_in_bytes": str(2048 * 2**20),
                           "sys/fs/cgroup/memory/memory.usage_in_bytes": str(48 * 2**20)})
    assert resources._linux(root).total_mb == 2048
    (root / "sys/fs/cgroup/memory/memory.limit_in_bytes").write_text(str(2**63 - 4096))
    assert resources._linux(root).source == "meminfo"


def test_unknown_memory_never_blocks(tmp_path):
    m = resources._linux(tmp_path)  # no /proc at all
    assert m.total_mb is None and fit("large-v3", m) == "unknown"


def test_this_machine_reports_memory():
    m = resources.memory()
    assert m.total_mb is None or m.total_mb > 256  # real reading on the test host


def test_fit_and_suggestion():
    small_vm = Memory(total_mb=1024, available_mb=600, source="test")
    assert fit("tiny", small_vm) == "ok"
    assert fit("base", small_vm) == "ok"
    assert fit("small", small_vm) == "too_big"  # 1000 MB > 90 % of 1024
    assert largest_fitting(small_vm) == "base"
    busy = Memory(total_mb=16_384, available_mb=1_500, source="test")
    assert fit("medium", busy) == "tight" and fit("small", busy) == "ok"
    assert largest_fitting(Memory(300, 300, "test")) is None
    report = resources.report(small_vm)
    assert report["models"]["small"] == "too_big" and report["totalMb"] == 1024


def test_engine_refuses_a_model_that_cannot_fit_without_loading_it(tmp_path, monkeypatch):
    monkeypatch.setenv("IC_MEMORY_MB", "1024,700")
    loaded = []
    eng = WhisperEngine(tmp_path, loader=lambda *a, **kw: loaded.append(a) or object())
    with pytest.raises(ModelLoadError) as e:
        eng.ensure_loaded("small", "cpu", "int8")
    assert loaded == []  # never attempted: no OOM kill
    assert eng.state == "error" and "Not enough memory" in str(e.value) and "Choose 'base'" in str(e.value)
    eng.ensure_loaded("base", "cpu", "int8")  # the suggestion works
    assert eng.state == "ready" and eng.warning is None


def test_engine_warns_but_loads_when_memory_is_tight(tmp_path, monkeypatch):
    monkeypatch.setenv("IC_MEMORY_MB", "16384,800")
    eng = WhisperEngine(tmp_path, loader=lambda *a, **kw: object())
    eng.ensure_loaded("small", "cpu", "int8")
    assert eng.state == "ready" and "only 0.8 GB is free" in eng.status()["warning"]


def test_gpu_models_skip_the_ram_check(tmp_path, monkeypatch):
    monkeypatch.setenv("IC_MEMORY_MB", "1024,500")
    eng = WhisperEngine(tmp_path, loader=lambda *a, **kw: object())
    eng.ensure_loaded("large-v3", "cuda", "float16")  # runs from VRAM
    assert eng.state == "ready"


def test_memory_error_during_load_is_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("IC_MEMORY_MB", "16384,16000")

    def boom(*a, **kw):
        raise MemoryError()

    eng = WhisperEngine(tmp_path, loader=boom)
    with pytest.raises(ModelLoadError, match="Ran out of memory"):
        eng.ensure_loaded("medium", "cpu", "int8")


async def test_a_failing_model_is_reported_once_not_per_utterance(ctx, monkeypatch):
    monkeypatch.setenv("IC_MEMORY_MB", "512,400")  # nothing but tiny fits; settings ask for small
    events = []
    ctx.stt.emit = events.append
    ctx.stt.start()
    from app.stt.segmenter import Utterance
    for i in range(5):
        ctx.stt._submit("system", Utterance("final", np.zeros(1600, np.float32), i * 1_000_000, i * 1_000_000 + 100_000))
    import asyncio
    for _ in range(60):
        await asyncio.sleep(0.05)
        if len([e for e in events if e["type"] == "transcript.final"]) == 5:
            break
    errors = [e for e in events if e["type"] == "stt.error"]
    finals = [e for e in events if e["type"] == "transcript.final"]
    assert len(errors) == 1 and "Not enough memory" in errors[0]["data"]["message"]
    assert len(finals) == 5 and all(f["data"]["empty"] for f in finals)  # captions still close
    ctx.stt.stop()
