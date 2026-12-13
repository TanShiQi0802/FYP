import numpy as np

from _harness import raises
from vanguard_fl.crypto.prg import prg_bytes, prg_vector


def test_deterministic():
    seed = b"\x02" * 32
    assert np.array_equal(prg_vector(seed, 64), prg_vector(seed, 64))


def test_prefix_property():
    seed = b"\x03" * 32
    assert np.array_equal(prg_vector(seed, 16), prg_vector(seed, 64)[:16])


def test_labels_separate_streams():
    seed = b"\x04" * 32
    assert not np.array_equal(prg_vector(seed, 32, b"a"), prg_vector(seed, 32, b"b"))


def test_seeds_separate_streams():
    assert not np.array_equal(prg_vector(b"\x05" * 32, 32), prg_vector(b"\x06" * 32, 32))


def test_output_looks_uniform():
    v = prg_vector(b"\x07" * 32, 200_000).astype(np.float64) / 2**32
    assert abs(v.mean() - 0.5) < 0.01
    assert abs(v.std() - (1 / 12) ** 0.5) < 0.01
    raw = np.frombuffer(prg_bytes(b"\x08" * 32, 8192), dtype=np.uint8)
    assert len(np.unique(raw)) == 256
