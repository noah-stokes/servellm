# Runpod A40 tensor-parallel verification

On SmolLM2-1.7B-Instruct, revision `5a3eacc` passed the original two-rank logit check and reproduced all 512 single-GPU tokens on the eight benchmark requests. The [earlier revision](a40.md) failed the logit check and reproduced seven complete sequences.

## Numerical checks

The old row projections rounded each GPU's partial output to BF16 before the NCCL sum. Changing only the reduction precision still failed the original logit check. The repaired projections use a fixed inner-tile calculation on both GPU counts. Row projections accumulate FP32 tensor-core products into FP64 subtotals, sum across ranks, then convert through FP32 to BF16. Column projections keep a fixed FP32 accumulation order. The single-GPU path uses the same rounding sequence. Query, key, and value projections share one weight matrix and one launch.

- The nine engine tests passed on the rented GPU host. The original logit tolerances were retained. The two-rank speculative decoding check also passed.
- In the control-token case (IDs 1, 4, 8), one and two GPUs produced identical layer snapshots and the same greedy continuation. On the final position, both selected token 9690. Hugging Face Transformers selected 520 in both FP32 and BF16. This remaining reference discrepancy occurs on one GPU as well.
- Two-rank greedy generation matched the FP32 Transformers reference through EOS or eight generated tokens on three text prompts: “The capital of France is”, “Water freezes at”, and “The largest planet in our solar system is”.
- The fused regression exercises eight seeded 128-token prompts, 64 generated tokens each, and the continuous scheduler. Run it with `torchrun --standalone --nproc-per-node=2 -m tests.tp_batch_check MODEL`.

## Same-host performance

Two NVIDIA A40 GPUs in Runpod EU-SE-1, BF16 weights, SmolLM2-1.7B-Instruct, PyTorch 2.8.0+cu128, and Transformers 4.55.4. Each engine ran separately with the same seeded token IDs. Each number is the median across five warmed runs. ServeLLM used fused kernels and a captured decode batch size of eight. Both two-GPU engines used NCCL with P2P and InfiniBand disabled. vLLM used its NCCL all-reduce path.

| Engine | GPUs | Output tokens/s | TTFT (ms) | Inter-token (ms) |
|---|---:|---:|---:|---:|
| ServeLLM before fix | 1 | 630.6 | 81.0 | 10.6 |
| ServeLLM before fix | 2 | 777.9 | 98.9 | 7.6 |
| ServeLLM after fix | 1 | 602.9 | 104.8 | 10.5 |
| ServeLLM after fix | 2 | 620.9 | 138.9 | 9.2 |
| vLLM 0.10.2 | 1 | 869.6 | 50.9 | 8.5 |
| vLLM 0.10.2 | 2 | 1073.5 | 63.9 | 6.6 |

The corrected two-rank run reproduced all eight sequences. The wider reductions and fixed projection tiles cost throughput, especially across ranks. The original cross-engine timings in the Montréal report describe the earlier code and a different host.

[Individual runs and profiling summary](a40-parity-runs.json)

## Profiling

A warmed eight-token Nsight Systems capture recorded 6,080 kernels on one A40. Across the capture, 192 fused SwiGLU launches used 31.205 ms, 576 projection launches used 25.851 ms, and 192 paged-attention launches used 0.929 ms. Disassembly of a compiled SwiGLU kernel showed BF16 `HMMA.16816.F32.BF16` instructions.

Nsight Compute returned `ERR_NVGPUCTRPERM` for a hardware-counter probe on the Swedish Secure Cloud A40. The Montréal host in the original run returned the same permission error. A separate Community Cloud RTX 4090 failed CUDA initialization on a plain allocation before it could profile the probe. No hardware-counter measurements are available from these hosts.
