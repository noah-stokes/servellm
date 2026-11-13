import ctypes
from functools import lru_cache

import torch
import triton
import triton.language as tl

from .native import library_path


@lru_cache
def launcher():
    function = ctypes.CDLL(str(library_path("servellm_cuda"))).launch_attention
    function.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
    function.restype = ctypes.c_int
    return function


def attention(q, k, v, pages, pos, page_size):
    if q.shape[-1] > 256:
        raise ValueError("fused attention supports head dimensions up to 256")
    out = torch.empty_like(q)
    tensors = (q, k, v, pages, pos, out)
    status = launcher()(*(t.data_ptr() for t in tensors), *q.shape[:2], k.shape[1],
                        q.shape[2], page_size, pages.shape[1], torch.cuda.current_stream(q.device).cuda_stream)
    if status:
        raise RuntimeError(f"paged attention launch failed ({status})")
    return out


@triton.jit
def _norm(X, Update, Weight, Sum, Norm, D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    idx = row * D + col
    x = tl.load(X + idx, col < D, 0) + tl.load(Update + idx, col < D, 0)
    x = x.to(tl.bfloat16).to(tl.float32)
    tl.store(Sum + idx, x, col < D)
    scale = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    weight = tl.load(Weight + col, col < D, 0)
    tl.store(Norm + idx, (x * scale).to(tl.bfloat16) * weight, col < D)


def residual_norm(x, update, weight, eps):
    total, norm = torch.empty_like(x), torch.empty_like(x)
    _norm[(len(x),)](x, update, weight, total, norm, x.shape[1], eps, triton.next_power_of_2(x.shape[1]))
    return total, norm


@triton.autotune(configs=[triton.Config({"BM": m, "BN": n, "BK": 32})
                          for m, n in [(16, 32), (32, 64), (64, 64)]], key=["M", "N", "K"])
@triton.jit
def _swiglu(X, Gate, Up, Out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    gate = tl.full((BM, BN), 0, tl.float32)
    up = tl.full((BM, BN), 0, tl.float32)
    for block in range(tl.cdiv(K, BK)):
        k = block * BK + ks
        x = tl.load(X + rows[:, None] * K + k[None, :], (rows[:, None] < M) & (k[None, :] < K), 0)
        offsets = cols[:, None] * K + k[None, :]
        mask = (cols[:, None] < N) & (k[None, :] < K)
        gate += tl.dot(x, tl.trans(tl.load(Gate + offsets, mask, 0)))
        up += tl.dot(x, tl.trans(tl.load(Up + offsets, mask, 0)))
    out = gate * tl.sigmoid(gate) * up
    tl.store(Out + rows[:, None] * N + cols[None, :], out, (rows[:, None] < M) & (cols[None, :] < N))


def swiglu(x, gate, up):
    m, k = x.shape
    n = gate.shape[0]
    out = x.new_empty((m, n))
    grid = lambda meta: (triton.cdiv(m, meta["BM"]), triton.cdiv(n, meta["BN"]))
    _swiglu[grid](x, gate, up, out, m, n, k)
    return out
