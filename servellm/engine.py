import json
from pathlib import Path
from operator import index
from collections import deque
from dataclasses import dataclass, field
from itertools import count

from .model import Decoder
from .speculative import check_tokenizers, speculate


@dataclass
class Request:
    prompt: list[int]
    budget: int
    reservation: int
    pages: list[int] = field(default_factory=list)
    output: list[int] = field(default_factory=list)
    cursor: int = 0


@dataclass(frozen=True)
class Token:
    request_id: int
    token_id: int
    finished: bool


class Engine:
    def __init__(self, directory, step_tokens=128, draft_directory=None, proposal_window=4, **options):
        if step_tokens < 1:
            raise ValueError("step_tokens must be positive")
        self.model = Decoder(directory, **options)
        self.speculative = bool(draft_directory)
        self.draft = None
        self.proposal_window = proposal_window
        self.speculation_stats = (0, 0)
        if draft_directory:
            check_tokenizers(directory, draft_directory)
            if proposal_window < 1:
                raise ValueError("proposal_window must be positive")
            config = json.loads((Path(draft_directory) / "config.json").read_text())
            self.draft_limit = min(self.model.limit, config["max_position_embeddings"])
            if self.model.parallel.rank == 0:
                self.draft = Decoder(draft_directory, **{**options, "tp_size": 1})
        self.step_tokens = step_tokens
        self.free = list(range(self.model.num_pages))
        self.waiting = deque()
        self.active = {}
        self.ids = count()
        self.reserved = 0

    def submit(self, prompt, max_new_tokens=32):
        prompt = [index(token) for token in prompt]
        max_new_tokens = index(max_new_tokens)
        if not prompt or max_new_tokens < 1 or len(prompt) + max_new_tokens - 1 > self.model.limit:
            raise ValueError("prompt and generation budget must fit the context")
        if any(t < 0 or t >= self.model.config["vocab_size"] for t in prompt):
            raise ValueError("invalid token id")
        page_size = self.model.page_size
        reservation = (len(prompt) + max_new_tokens - 2) // page_size + 1
        key = next(self.ids)
        self.waiting.append((key, Request(prompt, max_new_tokens, reservation)))
        return key

    def cancel(self, key):
        request = self.active.pop(key, None)
        if request is None:
            self.waiting = deque(item for item in self.waiting if item[0] != key)
        else:
            self.free.extend(request.pages)
            self.reserved -= request.reservation

    def step(self):
        while self.waiting:
            key, request = self.waiting[0]
            if self.reserved + request.reservation > self.model.num_pages:
                break
            self.waiting.popleft()
            self.active[key] = request
            self.reserved += request.reservation

        tokens, positions, tables, chunks = [], [], [], []
        for key, req in self.active.items():
            available = self.step_tokens - len(tokens)
            if not available:
                break
            chunk = req.prompt[req.cursor:req.cursor + available] or req.output[-1:]
            end = req.cursor + len(chunk)
            while len(req.pages) * self.model.page_size < end:
                req.pages.append(self.free.pop())
            tokens.extend(chunk)
            positions.extend(range(req.cursor, end))
            tables.extend([req.pages] * len(chunk))
            chunks.append((key, end, len(tokens) - 1))
        if not tokens:
            return []
        decode = all(self.active[key].output for key, _, _ in chunks)
        next_ids = self.model.batch(tokens, positions, tables, decode=decode).argmax(-1).tolist()
        events = []
        for key, end, row in chunks:
            req = self.active[key]
            req.cursor = end
            if end >= len(req.prompt):
                token = next_ids[row]
                req.output.append(token)
                finished = token == self.model.config.get("eos_token_id") or len(req.output) == req.budget
                events.append(Token(key, token, finished))
                if finished:
                    self.cancel(key)
                    continue
            self.active[key] = self.active.pop(key)
        return events

    def generate(self, prompt, max_new_tokens=32):
        if self.active or self.waiting:
            raise RuntimeError("use step() to drain outstanding requests first")
        self.submit(prompt, max_new_tokens)
        if self.speculative:
            _, request = self.waiting.pop()
            if len(request.prompt) + request.budget - 1 > self.draft_limit:
                raise ValueError("generation exceeds draft context")
            tokens, self.speculation_stats = speculate(
                self.model, self.draft, request.prompt, request.budget, self.proposal_window
            )
            return tokens
        output = []
        while self.active or self.waiting:
            output.extend(event.token_id for event in self.step())
        return output
