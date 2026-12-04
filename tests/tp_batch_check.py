"""Run with torchrun --standalone --nproc-per-node=2 -m tests.tp_batch_check MODEL."""
import random
import sys

import torch

from servellm import Engine


def collect(engine, prompts):
    engine.model.config["eos_token_id"] = None
    requests = {engine.submit(prompt, 64): [] for prompt in prompts}
    while engine.active or engine.waiting:
        for event in engine.step():
            requests[event.request_id].append(event.token_id)
    return list(requests.values())


def main():
    path = sys.argv[1]
    sharded = Engine(path, device="cuda", fused=True, tp_size=2)
    reference = Engine(path, device="cuda", fused=True)
    rng = random.Random(42)
    vocab = reference.model.config["vocab_size"]
    prompts = [[rng.randrange(vocab) for _ in range(128)] for _ in range(8)]
    actual = collect(sharded, prompts)
    expected = collect(reference, prompts)
    for i, (tokens, baseline) in enumerate(zip(actual, expected)):
        assert tokens == baseline, f"tensor-parallel tokens diverged on request {i}"
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
