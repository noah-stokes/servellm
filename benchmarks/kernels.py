"""Measure BF16 kernels on a single GPU after checking their outputs."""
import argparse
import json

import torch
import torch.nn.functional as F

from servellm.cuda import reference_attention


def elapsed_ms(function, repeats):
    for _ in range(5):
        function()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        function()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repeats


def compare(name, rows, baseline, fused, repeats):
    reference = baseline()
    actual = fused()
    torch.testing.assert_close(actual.float(), reference.float(), atol=0.035, rtol=0.05)
    return {"kernel": name, "rows": rows, "baseline_ms": elapsed_ms(baseline, repeats),
            "fused_ms": elapsed_ms(fused, repeats)}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    from servellm import kernels

    torch.manual_seed(42)
    dtype = {"device": "cuda", "dtype": torch.bfloat16}
    results = []
    for rows in (1, 8, 128):
        x = torch.randn((rows, 2048), **dtype)
        gate, up = [torch.randn((8192, 2048), **dtype) / 2048**0.5 for _ in range(2)]
        def baseline_mlp():
            return F.silu(F.linear(x, gate)) * F.linear(x, up)
        results.append(compare("swiglu", rows, baseline_mlp, lambda: kernels.swiglu(x, gate, up), args.repeats))

        length = 256
        pages = torch.randperm(rows * length // 16, device="cuda").reshape(rows, -1)
        positions = torch.full((rows,), length - 1, device="cuda")
        query = torch.randn((rows, 32, 64), **dtype)
        keys, values = [torch.randn((rows * length, 32, 64), **dtype) for _ in range(2)]
        inputs = (query, keys, values, pages, positions, 16)
        results.append(compare("attention", rows, lambda: reference_attention(*inputs),
                               lambda: kernels.attention(*inputs), args.repeats))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
