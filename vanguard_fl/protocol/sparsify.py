from __future__ import annotations
import hashlib
from typing import Tuple
import numpy as np
from ..crypto.prg import prg_bytes
from .topology import _uniform_below

def sparsity_seed(round_seed: bytes, round_no: int) -> bytes:
    h = hashlib.sha256()
    h.update(b"vanguard-randk-v1")
    h.update(round_seed)
    h.update(int(round_no).to_bytes(8, "big"))
    return h.digest()

def rand_k_indices(seed: bytes, dim: int, k: int) -> np.ndarray:
    k = int(min(max(k, 1), dim))
    if k == dim:
        return np.arange(dim, dtype=np.int64)
    stream = prg_bytes(seed, 8 * k + 256, label=b"vanguard-randk")
    arr = np.arange(dim, dtype=np.int64)
    offset = 0
    for i in range(k):
        j, offset = _uniform_below(stream, offset, dim - i)
        j += i
        if j != i:
            arr[i], arr[j] = arr[j], arr[i]
    return np.sort(arr[:k])

def sparsify(vec: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return np.asarray(vec)[indices]

def densify(sparse_vec: np.ndarray, indices: np.ndarray, dim: int) -> np.ndarray:
    out = np.zeros(dim, dtype=np.float64)
    out[indices] = sparse_vec
    return out

def plan(dim: int, ratio: float, round_seed: bytes, round_no: int) -> Tuple[np.ndarray, int]:
    k = max(1, int(round(dim * float(ratio))))
    return rand_k_indices(sparsity_seed(round_seed, round_no), dim, k), k
