import argparse
from collections import defaultdict
from contextlib import nullcontext
import gc
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess
import time

import torch


def make_runner(args, prompts):
    if args.backend == "vllm":
        from vllm import EngineArgs, LLMEngine, SamplingParams
        engine = LLMEngine.from_engine_args(EngineArgs(
            model=args.model, dtype="bfloat16", tensor_parallel_size=args.tp_size,
            enable_prefix_caching=False, disable_custom_all_reduce=args.disable_custom_all_reduce,
            max_model_len=args.prompt_length + args.output_length,
        ))
        params = SamplingParams(temperature=0, max_tokens=args.output_length, ignore_eos=True,
                                detokenize=False)
        sequence = 0

        def run():
            nonlocal sequence
            counts = defaultdict(int)
            for prompt in prompts:
                engine.add_request(str(sequence), {"prompt_token_ids": prompt}, params)
                sequence += 1
            while engine.has_unfinished_requests():
                for reply in engine.step():
                    key = reply.request_id
                    tokens = reply.outputs[0].token_ids
                    for _ in tokens[counts[key]:]:
                        yield key
                    counts[key] = len(tokens)
        return run

    from servellm import Engine
    pages = args.concurrency * ((args.prompt_length + args.output_length + 15) // 16)
    engine = Engine(args.model, device=args.device, num_pages=pages, fused=args.fused,
                    graph_sizes=args.graph_sizes, tp_size=args.tp_size, draft_directory=args.draft)
    engine.model.config["eos_token_id"] = None

    def run():
        if args.draft:
            output = engine.generate(prompts[0], args.output_length)
            run.speculation = engine.speculation_stats
            yield from [0] * len(output)
            return
        for prompt in prompts:
            engine.submit(prompt, args.output_length)
        while engine.active or engine.waiting:
            region = torch.cuda.nvtx.range("scheduler step") if args.device == "cuda" else nullcontext()
            with region:
                events = engine.step()
            for event in events:
                yield event.request_id
    return run


def measure(run, args):
    arrivals = defaultdict(list)
    started = time.perf_counter()
    for key in run():
        arrivals[key].append(time.perf_counter())
    seconds = time.perf_counter() - started
    if len(arrivals) != args.concurrency or any(len(t) != args.output_length for t in arrivals.values()):
        raise RuntimeError("incomplete workload")
    result = {"seconds": seconds, "output_tokens_per_s": args.output_length * args.concurrency / seconds}
    if args.draft:
        accepted, proposed = run.speculation
        result.update(accepted=accepted, proposed=proposed)
    else:
        result["median_ttft_ms"] = 1000 * statistics.median(t[0] - started for t in arrivals.values())
        gaps = [b - a for times in arrivals.values() for a, b in zip(times, times[1:])]
        result["median_inter_token_ms"] = 1000 * statistics.median(gaps) if gaps else None
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=["servellm", "vllm"])
    parser.add_argument("model")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--prompt-length", type=int, default=128)
    parser.add_argument("--output-length", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--fused", action="store_true")
    parser.add_argument("--draft")
    parser.add_argument("--disable-custom-all-reduce", action="store_true",
                        help="use NCCL for vLLM tensor-parallel reductions")
    parser.add_argument("--graph-sizes", nargs="+", type=int, default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.prompt_length, args.output_length, args.repeats, args.concurrency) < 1:
        parser.error("workload dimensions must be positive")
    if args.disable_custom_all_reduce and args.backend != "vllm":
        parser.error("--disable-custom-all-reduce applies to vLLM")
    if args.draft and (args.backend != "servellm" or args.concurrency != 1):
        parser.error("draft benchmarks require ServeLLM and concurrency one")
    if args.backend == "vllm" and (args.fused or args.graph_sizes or args.device != "cuda"):
        parser.error("vLLM uses its own CUDA backend settings")
    config = json.loads((Path(args.model) / "config.json").read_text())
    rng = random.Random(42)
    prompts = [[rng.randrange(config["vocab_size"]) for _ in range(args.prompt_length)]
               for _ in range(args.concurrency)]
    run = make_runner(args, prompts)
    list(run())
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    monitor = None
    if args.device == "cuda" and rank == 0:
        memory_log = args.output.with_suffix(".gpu.csv").open("w")
        monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.used",
                                    "--format=csv,noheader,nounits", "-lms", "100"], stdout=memory_log)
    try:
        samples = [measure(run, args) for _ in range(args.repeats)]
    finally:
        if monitor:
            monitor.terminate()
            monitor.wait()
            memory_log.close()
    if rank == 0:
        peak = {}
        if monitor:
            for line in args.output.with_suffix(".gpu.csv").read_text().splitlines():
                index, _, _, used = line.split(",")
                peak[index] = max(peak.get(index, 0), int(used))
        report = {"configuration": vars(args), "torch": torch.__version__, "cuda": torch.version.cuda,
                  "workload_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
                  "sampled_device_peak_mib": peak, "runs": samples}
        args.output.write_text(json.dumps(report, default=str, indent=2) + "\n")
    if torch.distributed.is_initialized():
        torch.cuda.synchronize()
        del run
        gc.collect()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
