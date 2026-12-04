# ServeLLM

ServeLLM runs Llama-style language models on a CPU or across NVIDIA GPUs. Give it a prompt and it generates text one token at a time. Submit several prompts and the scheduler batches them together as requests arrive and finish.

## Results

ServeLLM generated **603 output tokens/s on one NVIDIA A40 and 621 on two**. On the same machine, vLLM 0.10.2 reached **870 and 1,074 tokens/s**. Both engines ran SmolLM2-1.7B-Instruct in BF16 with the same eight concurrent prompts. Each prompt contained 128 tokens and generated 64 more. The charts show medians across five runs after warm-up.

![Generation throughput and time between tokens on one and two A40s. ServeLLM delivered 602.9 and 620.9 tokens/s with gaps of 10.5 and 9.2 ms. vLLM delivered 869.6 and 1073.5 tokens/s with gaps of 8.5 and 6.6 ms.](benchmarks/reports/a40-comparison.png)

The second GPU gave ServeLLM a modest throughput gain on this workload. Once generation started, the median gap between tokens fell from 10.5 to 9.2 ms, but the median wait for the first token rose from 105 to 139 ms. The one- and two-GPU runs produced **the same 512 tokens**. Both also matched FP32 Transformers on three ordinary text prompts. A separate control-token test still produced a different next token from Transformers on both GPU counts. [Benchmark report](benchmarks/reports/a40-parity.md) · [Raw measurements](benchmarks/reports/a40-parity-runs.json)

A warmed Nsight Systems trace showed where GPU time went during an eight-token generation: fused SwiGLU kernels took 31.2 ms in total, projections took 25.9 ms, and paged attention took 0.93 ms. The host restricted access to the hardware counters needed for Nsight Compute.

## Architecture

**From prompt to batch.** The CLI tokenizes the prompt. The Python engine takes token IDs directly. On each step, the scheduler admits requests that fit in memory and spends a token budget on reading prompts and advancing unfinished generations. A short request can finish and release its pages while longer requests keep running.

**From batch to next token.** Each decoder layer stores its attention keys and values in fixed-size pages. A request’s page table tells the attention kernel where its earlier tokens live, so the engine can reuse that history on the next step. The CPU path uses PyTorch projections and C++20 paged attention. The GPU path uses BF16 weights and Triton projections. Fused mode adds tiled CUDA attention, residual normalization, and an autotuned SwiGLU kernel. CUDA Graphs can replay decode steps for selected batch sizes.

**Across two GPUs.** Each GPU owns a slice of the attention heads and MLP channels. NCCL combines their partial outputs before the decoder moves on. The projections use fixed tiles, and row-sharded sums stay in higher precision through the reduction. This resolved the rounding differences that caused one request in the original benchmark to diverge across GPU counts. [Original measurements](benchmarks/reports/a40.md)

**With a draft model.** For a single blocking generation, a smaller model can propose several tokens at once. The target checks them in one pass, accepts the matching prefix, and supplies the next token. With tensor parallelism, the draft runs on the first GPU. The extra model has a cost: in the original single-request benchmark, the target accepted 49 of 57 proposals, yet generation slowed from 56.7 to 36.6 tokens/s.

## Run ServeLLM

Run the commands from the repository root. You’ll need Python 3.12 and a C++20 compiler. For CUDA, use Linux with a BF16-capable Ampere-or-newer GPU, a compatible driver, and CUDA Toolkit 12.8.

### Generate text

Create a virtual environment. For a GPU build, install the CUDA wheel before installing the project.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
# GPU builds only
# python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install cmake ninja pytest -e .
```

Build the native library. Add `-DSERVELLM_CUDA=ON` to the first command for GPU support.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
python -m pytest -q
```

Download the small checkpoint and generate a completion on CPU. On a GPU build, append `--device cuda --fused` to the generation command.

```sh
hf download HuggingFaceTB/SmolLM2-135M-Instruct \
  --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac \
  --local-dir /tmp/smol-draft --include '*.safetensors' '*.json' '*.txt' '*.model'
servellm generate /tmp/smol-draft "The capital of France is" --max-new-tokens 12
```

### Batch requests in Python

`submit` returns a request ID. Each call to `step` returns newly generated tokens tagged with that ID.

```python
from transformers import AutoTokenizer
from servellm import Engine

path = "/tmp/smol-draft"
tokenizer = AutoTokenizer.from_pretrained(path)
engine = Engine(path)
outputs = {}
for prompt in ["The capital of France is", "Water freezes at"]:
    request = engine.submit(tokenizer.encode(prompt), max_new_tokens=12)
    outputs[request] = []

while outputs:
    for event in engine.step():
        outputs[event.request_id].append(event.token_id)
        if event.finished:
            tokens = outputs.pop(event.request_id)
            print(event.request_id, tokenizer.decode(tokens, skip_special_tokens=True))
```

### Run on two GPUs

Download the benchmark target, then launch one process per GPU. To try speculative decoding, append `--draft /tmp/smol-draft` to the generation command.

```sh
hf download HuggingFaceTB/SmolLM2-1.7B-Instruct \
  --revision 31b70e2e869a7173562077fd711b654946d38674 \
  --local-dir /tmp/smol-target --include '*.safetensors' '*.json' '*.txt' '*.model'
torchrun --standalone --nproc-per-node=2 --no-python \
  servellm generate /tmp/smol-target "Once upon a time" --device cuda --tp-size 2 --fused
```

To check token agreement or time the eight-request workload, run the following from the same environment. The A40 report records the NCCL transport settings used on the benchmark host. [Reproduction settings](benchmarks/reports/a40.md#reproduce)

```sh
torchrun --standalone --nproc-per-node=2 -m tests.tp_check /tmp/smol-target /tmp/smol-draft
torchrun --standalone --nproc-per-node=2 -m tests.tp_batch_check /tmp/smol-target
torchrun --standalone --nproc-per-node=2 -m benchmarks.run servellm /tmp/smol-target \
  --tp-size 2 --fused --graph-sizes 8 --output results/serve-tp2.json
```
