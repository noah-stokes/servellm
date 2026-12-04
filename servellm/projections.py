import torch
import triton
import triton.language as tl


@triton.jit
def _projection(X, W, Out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, ROW: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    offsets = tl.arange(0, BK)
    total = tl.full((BM, BN), 0, tl.float64 if ROW else tl.float32)
    for block in range(tl.cdiv(K, BK)):
        k = block * BK + offsets
        x = tl.load(X + rows[:, None] * K + k[None, :],
                    (rows[:, None] < M) & (k[None, :] < K), 0)
        w = tl.load(W + cols[:, None] * K + k[None, :],
                    (cols[:, None] < N) & (k[None, :] < K), 0)
        # Keep row-sharded subtotals wide until every rank has contributed.
        if ROW:
            total += tl.dot(x, tl.trans(w)).to(tl.float64)
        else:
            total = tl.dot(x, tl.trans(w), total)
    if Out.dtype.element_ty == tl.bfloat16:
        total = total.to(tl.float32)
    tl.store(Out + rows[:, None] * N + cols[None, :], total,
             (rows[:, None] < M) & (cols[None, :] < N))


def project(inputs, weight, dtype, *, row_parallel):
    rows, width = inputs.shape
    outputs = weight.shape[0]
    result = torch.empty((rows, outputs), device=inputs.device, dtype=dtype)
    _projection[(triton.cdiv(rows, 16), triton.cdiv(outputs, 64))](
        inputs, weight, result, rows, outputs, width, 16, 64, 128, row_parallel)
    return result
