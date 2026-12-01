"""Run with torchrun --standalone --nproc-per-node=2 -m tests.tp_check MODEL."""
import sys

import torch

from servellm import Engine


def main():
    path = sys.argv[1]
    model = Engine(path, device="cuda", tp_size=2)
    reference = Engine(path, device="cuda")
    inputs = ([1, 4, 8], [0, 1, 2], [[0]] * 3)
    actual = model.model.batch(*inputs)
    expected = reference.model.batch(*inputs)
    torch.testing.assert_close(actual, expected, atol=0.125, rtol=0.05)
    assert model.generate(inputs[0], 8) == reference.generate(inputs[0], 8)
    if len(sys.argv) == 3:
        expected = model.generate(inputs[0], 12)
        del model, reference
        torch.cuda.empty_cache()
        engine = Engine(path, device="cuda", tp_size=2, draft_directory=sys.argv[2])
        assert engine.generate(inputs[0], 12) == expected
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
