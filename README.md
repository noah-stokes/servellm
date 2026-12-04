# ServeLLM

An offline greedy inference engine for bias-free Llama checkpoints. Python runs the decoder and request scheduler, PyTorch runs CPU projections, and a C++20 kernel implements paged attention on CPU. On GPU, fixed-tile Triton projections keep the attention and MLP reductions consistent across tensor-parallel ranks. Linux CUDA builds add a BF16 attention kernel, Triton projections and normalization, decode graphs, and NCCL tensor parallelism.

## Build and run

Use Python 3.12 in a virtual environment, with a C++ compiler. Run from the checkout and install in editable mode so the Python package can find the native library in the build directory.

```sh
python -m pip install cmake ninja pytest -e .
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
python -m pytest -q
hf download HuggingFaceTB/SmolLM2-135M-Instruct --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --local-dir /tmp/smol-draft --include '*.safetensors' '*.json' '*.txt' '*.model'
servellm generate /tmp/smol-draft "The capital of France is" --max-new-tokens 12
```

The CLI accepts a raw text prompt. The Python API takes token IDs. Calls to one engine are serialized. Use the scheduler for overlapping requests.

```python
from servellm import Engine

engine = Engine("/tmp/smol-draft", page_size=16, num_pages=128, step_tokens=64)
first = engine.submit([1, 12, 42], max_new_tokens=8)
second = engine.submit([1, 17], max_new_tokens=16)
while engine.active or engine.waiting:
    for event in engine.step():
        print(event.request_id, event.token_id, event.finished)
```

The allocator reserves capacity at admission and assigns physical pages as tokens arrive. A step processes up to its token budget and rotates unfinished requests. Cancellation releases pages immediately. Greedy speculation uses the blocking generation API and verifies a draft block in one target pass. Both models overwrite rejected KV suffixes on the next pass.

## NVIDIA verification

Use a Linux host with two Ampere-or-newer GPUs, BF16 support, an NVIDIA driver compatible with the PyTorch CUDA build, CUDA Toolkit 12.8, and Nsight Systems and Compute. Install the CUDA 12.8 PyTorch 2.8.0 wheel and its matching Triton and NCCL dependencies before the editable install. Set TORCH_BLAS_PREFER_CUBLASLT=1 for the PyTorch BLAS operations in the benchmark environment. Fused attention, fused MLP operations, and graph capture are opt-in.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install cmake ninja pytest -e .
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSERVELLM_CUDA=ON
cmake --build build
python -m pytest -q
hf download HuggingFaceTB/SmolLM2-1.7B-Instruct --revision 31b70e2e869a7173562077fd711b654946d38674 --local-dir /tmp/smol-target --include '*.safetensors' '*.json' '*.txt' '*.model'
torchrun --standalone --nproc-per-node=2 -m tests.tp_check /tmp/smol-target /tmp/smol-draft
torchrun --standalone --nproc-per-node=2 -m tests.tp_batch_check /tmp/smol-target
torchrun --standalone --nproc-per-node=2 --no-python servellm generate /tmp/smol-target "Once upon a time" --device cuda --tp-size 2 --fused --draft /tmp/smol-draft
```

Both ranks must receive the same requests in the same order. The target shards attention heads and MLP channels. Each layer reduces the attention output and down projection across ranks. Embeddings and logits are replicated. The draft runs on rank zero.

## Benchmarks and profiles

Use dedicated GPUs. Run each engine separately on the same devices. The harness generates identical seeded prompt IDs, forces fixed output lengths, warms up once, and records five runs. The workload digest should match across reports. Latencies measure offline token delivery from submission. Device memory is sampled every 100 ms across the host and includes allocations from other processes.

```sh
export TORCH_BLAS_PREFER_CUBLASLT=1
python -m benchmarks.kernels
python -m benchmarks.run servellm /tmp/smol-target --output results/eager.json
python -m benchmarks.run servellm /tmp/smol-target --fused --graph-sizes 8 --output results/fused.json
torchrun --standalone --nproc-per-node=2 -m benchmarks.run servellm /tmp/smol-target --tp-size 2 --fused --output results/tp2.json
python -m benchmarks.run servellm /tmp/smol-target --concurrency 1 --draft /tmp/smol-draft --output results/draft.json
```

Install vLLM 0.10.2 in a separate Python 3.12 environment and run from the same checkout. Use a single launcher process for vLLM at both tensor-parallel sizes.

```sh
python -m pip install vllm==0.10.2 transformers==4.55.4
python -m benchmarks.run vllm /tmp/smol-target --output results/vllm.json
python -m benchmarks.run vllm /tmp/smol-target --tp-size 2 --output results/vllm-tp2.json
```

Run profiles from the ServeLLM environment. Compare the eager and fused runs at matching shapes. Inspect launch gaps and NCCL overlap in Systems, then inspect occupancy, shared memory, and memory throughput in Compute.

```sh
mkdir -p results
nsys profile --trace=cuda,nvtx,osrt -o results/timeline torchrun --standalone --nproc-per-node=2 -m benchmarks.run servellm /tmp/smol-target --tp-size 2 --fused --repeats 1 --output results/profile.json
ncu --target-processes all --kernel-name regex:paged_attention --launch-count 4 --set full -o results/attention python -m benchmarks.run servellm /tmp/smol-target --fused --repeats 1 --output results/compute.json
```

See the [original A40 benchmark](benchmarks/reports/a40.md) for the vLLM comparison and the [two-GPU follow-up](benchmarks/reports/a40-parity.md) for the corrected projections, regression checks, and updated timings.
