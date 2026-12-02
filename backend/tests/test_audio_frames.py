from pathlib import Path

import numpy as np
import pytest

from app.audio_frames import FrameError, decode_frame

FIXTURE = Path(__file__).parent / "fixtures" / "chunk_v1.bin"


def test_decodes_frame_written_by_rust():
    """Golden bytes produced by the Rust encoder test (cargo test)."""
    f = decode_frame(FIXTURE.read_bytes())
    assert f.source == "system"
    assert (f.seq, f.start_us, f.wall_clock_ms, f.sample_rate) == (7, 1_500_000, 1_764_600_000_000, 16_000)
    assert f.discontinuity is True
    assert f.samples.tolist() == [0, 1, -1, 32767, -32768]
    assert f.duration_us == 312
    assert np.isclose(f.as_float32()[3], 1.0)


def test_rejects_malformed():
    data = FIXTURE.read_bytes()
    for bad in (data[:10], b"XXXX" + data[4:], data[:-1]):
        with pytest.raises(FrameError):
            decode_frame(bad)
