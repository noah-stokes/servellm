from .model import Decoder


class Engine:
    def __init__(self, directory, **options):
        self.model = Decoder(directory, **options)

    def generate(self, prompt, max_new_tokens=32):
        if not prompt or len(prompt) + max_new_tokens > self.model.limit:
            raise ValueError("prompt and output must fit the context")
        pages = list(range(self.model.num_pages))
        ids = list(prompt)
        positions = list(range(len(ids)))
        output = []
        for _ in range(max_new_tokens):
            logits = self.model.batch(ids, positions, [pages] * len(ids))
            token = logits[-1].argmax().item()
            output.append(token)
            if token == self.model.config.get("eos_token_id"):
                break
            ids, positions = [token], [positions[-1] + 1]
        return output
