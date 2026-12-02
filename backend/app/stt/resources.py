"""Memory available for the speech model, on every platform, without psutil.

Loading a model that doesn't fit gets the backend killed by the OS (Linux OOM
killer, macOS jetsam), which looks like a crash. We check first:

* **too_big:** the model can't fit even with everything else closed (more
  than 90 % of the memory this process may use). We refuse and suggest a
  smaller model.
* **tight:** it fits the machine but not what's free right now. We load it
  anyway and show a warning.

On Linux, container and VM memory limits (cgroup v1/v2) count as the
total. Unknown values never block anything.
"""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# Approximate resident memory while transcribing on CPU (int8), runtime included.
# Estimates from faster-whisper/CTranslate2 model sizes; GPU (float16) uses VRAM instead.
MODEL_RAM_MB: dict[str, int] = {"tiny": 400, "base": 550, "small": 1_000, "medium": 2_300, "large-v3": 4_500}
ORDER = list(MODEL_RAM_MB)
FIT_FRACTION = 0.9


@dataclass(frozen=True)
class Memory:
    total_mb: int | None  # what this process may use (cgroup limit if lower than RAM)
    available_mb: int | None  # free right now
    source: str

    def to_dict(self) -> dict:
        return {"totalMb": self.total_mb, "availableMb": self.available_mb, "source": self.source}


def _linux(root: Path = Path("/")) -> Memory:
    info: dict[str, int] = {}
    try:
        for line in (root / "proc/meminfo").read_text().splitlines():
            k, _, v = line.partition(":")
            info[k] = int(v.split()[0]) // 1024  # kB → MB
    except (OSError, ValueError):
        return Memory(None, None, "unknown")
    total, avail = info.get("MemTotal"), info.get("MemAvailable", info.get("MemFree"))
    source = "meminfo"
    limit = usage = None
    cg2 = root / "sys/fs/cgroup/memory.max"
    cg1 = root / "sys/fs/cgroup/memory/memory.limit_in_bytes"
    try:
        if cg2.exists():
            raw = cg2.read_text().strip()
            if raw != "max":
                limit = int(raw) // 2**20
                usage = int((root / "sys/fs/cgroup/memory.current").read_text()) // 2**20
        elif cg1.exists():
            raw_limit = int(cg1.read_text())
            if raw_limit < 2**60:  # "unlimited" is a huge number
                limit = raw_limit // 2**20
                usage = int((root / "sys/fs/cgroup/memory/memory.usage_in_bytes").read_text()) // 2**20
    except (OSError, ValueError):
        limit = usage = None
    if limit is not None and (total is None or limit < total):
        total, source = limit, "cgroup"
        if usage is not None:
            avail = min(avail if avail is not None else limit, max(0, limit - usage))
    return Memory(total, avail, source)


def _macos() -> Memory:
    try:
        total = int(subprocess.run(["/usr/sbin/sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=2).stdout) // 2**20
    except (OSError, ValueError, subprocess.SubprocessError):
        return Memory(None, None, "unknown")
    try:
        out = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True, timeout=2).stdout
        page = int(re.search(r"page size of (\d+)", out).group(1))  # type: ignore[union-attr]
        pages = {m.group(1): int(m.group(2)) for m in re.finditer(r"Pages (\w[\w ]*?):\s+(\d+)", out)}
        free = sum(pages.get(k, 0) for k in ("free", "inactive", "speculative", "purgeable"))
        return Memory(total, free * page // 2**20, "vm_stat")
    except (OSError, AttributeError, ValueError, subprocess.SubprocessError):
        return Memory(total, None, "sysctl")


def _windows() -> Memory:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    try:
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
            return Memory(None, None, "unknown")
    except (AttributeError, OSError):
        return Memory(None, None, "unknown")
    return Memory(st.ullTotalPhys // 2**20, st.ullAvailPhys // 2**20, "GlobalMemoryStatusEx")


def memory() -> Memory:
    if os.environ.get("IC_MEMORY_MB"):  # testing / power-user override: "total[,available]"
        parts = [int(x) for x in os.environ["IC_MEMORY_MB"].split(",")]
        return Memory(parts[0], parts[1] if len(parts) > 1 else parts[0], "override")
    if sys.platform.startswith("linux"):
        return _linux()
    if sys.platform == "darwin":
        return _macos()
    if sys.platform == "win32":
        return _windows()
    return Memory(None, None, "unknown")


def fit(model: str, mem: Memory) -> str:
    """'ok' | 'tight' | 'too_big' | 'unknown' for running `model` on the CPU."""
    need = MODEL_RAM_MB.get(model)
    if need is None or mem.total_mb is None:
        return "unknown"
    if need > mem.total_mb * FIT_FRACTION:
        return "too_big"
    if mem.available_mb is not None and need > mem.available_mb:
        return "tight"
    return "ok"


def largest_fitting(mem: Memory) -> str | None:
    fitting = [m for m in ORDER if fit(m, mem) in ("ok", "tight", "unknown")]
    return fitting[-1] if fitting else None


def report(mem: Memory | None = None) -> dict:
    mem = mem or memory()
    return {**mem.to_dict(), "models": {m: fit(m, mem) for m in ORDER}, "estimatesMb": MODEL_RAM_MB}
