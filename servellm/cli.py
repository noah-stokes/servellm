import argparse
from transformers import AutoTokenizer

from .engine import Engine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["generate"])
    parser.add_argument("model")
    parser.add_argument("prompt")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--draft")
    parser.add_argument("--fused", action="store_true")
    parser.add_argument("--graph-sizes", nargs="+", type=int, default=[])
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    engine = Engine(args.model, device=args.device, tp_size=args.tp_size, draft_directory=args.draft,
                    fused=args.fused, graph_sizes=args.graph_sizes)
    output = engine.generate(tokenizer.encode(args.prompt), args.max_new_tokens)
    if engine.model.parallel.rank == 0:
        print(tokenizer.decode(output, skip_special_tokens=True))
