"""In-memory API-key vault.

Keys live in the OS keychain, owned by the Tauri (Rust) process. Rust pushes
them to this process over the private stdin pipe; they are never written to
disk, logged, or returned by any endpoint.
"""

from __future__ import annotations

import threading


class SecretVault:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._values: dict[str, str] = {}

    def set(self, provider: str, value: str | None) -> None:
        with self._lock:
            if value:
                self._values[provider] = value
            else:
                self._values.pop(provider, None)

    def get(self, provider: str) -> str | None:
        with self._lock:
            return self._values.get(provider)

    def has(self, provider: str) -> bool:
        return self.get(provider) is not None

    def __repr__(self) -> str:  # never leak values via logs/tracebacks
        return f"SecretVault(providers={sorted(self._values)})"
