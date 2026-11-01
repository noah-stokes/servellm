import argparse
from transformers import AutoTokenizer

from .engine import Engine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["generate"])
    parser.add_argument("model")
    parser.add_argument("prompt")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    output = Engine(args.model).generate(tokenizer.encode(args.prompt), args.max_new_tokens)
    print(tokenizer.decode(output, skip_special_tokens=True))
