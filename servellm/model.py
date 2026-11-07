import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .cuda import reference_attention
from .native import cpu_attention


class Decoder:
    def __init__(self, directory, device="cpu", page_size=16, num_pages=128):
        path = Path(directory)
        self.config = c = json.loads((path / "config.json").read_text())
        if c["model_type"] != "llama" or c.get("rope_scaling") or c.get("attention_bias") or c.get("mlp_bias"):
            raise ValueError("expected a bias-free Llama checkpoint with standard RoPE")
        self.device = torch.device(device)
        self.dtype = torch.float32 if self.device.type == "cpu" else torch.bfloat16
        self.attention = cpu_attention if self.device.type == "cpu" else reference_attention
        self.weights = {}
        for shard in sorted(path.glob("*.safetensors")):
            for name, value in load_file(shard).items():
                self.weights[name] = value.to(self.device, self.dtype)
        self.heads = c["num_attention_heads"]
        self.kv_heads = c.get("num_key_value_heads", self.heads)
        self.width = c.get("head_dim") or c["hidden_size"] // self.heads
        self.page_size = page_size
        self.num_pages = num_pages
        self.limit = min(page_size * num_pages, c["max_position_embeddings"])
        shape = (c["num_hidden_layers"], 2, num_pages * page_size, self.kv_heads, self.width)
        self.cache = torch.empty(shape, dtype=self.dtype, device=self.device)
        bands = torch.arange(0, self.width, 2, device=self.device).float() / self.width
        angles = torch.outer(torch.arange(self.limit, device=self.device), c.get("rope_theta", 10000.) ** -bands)
        angles = torch.cat([angles, angles], dim=-1)
        self.cos = angles.cos().to(self.dtype)
        self.sin = angles.sin().to(self.dtype)

    def norm(self, x, weight):
        fp = x.float()
        return (fp * torch.rsqrt(fp.square().mean(-1, keepdim=True) + self.config["rms_norm_eps"])).to(x.dtype) * weight

    def rope(self, x, positions):
        left, right = x.chunk(2, dim=-1)
        rotated = torch.cat([-right, left], dim=-1)
        return (x * self.cos[positions, None] + rotated * self.sin[positions, None]).contiguous()

    @torch.inference_mode()
    def forward(self, tokens, positions, pages):
        x = self.weights["model.embed_tokens.weight"][tokens]
        slots = pages.gather(1, (positions // self.page_size)[:, None]).flatten() * self.page_size + positions % self.page_size
        for layer, (keys, values) in enumerate(self.cache.unbind()):
            prefix = f"model.layers.{layer}."
            def weight(name):
                return self.weights[prefix + name + ".weight"]

            h = self.norm(x, weight("input_layernorm"))
            def project(name):
                return F.linear(h, weight("self_attn." + name + "_proj")).view(len(x), -1, self.width)

            query = self.rope(project("q"), positions)
            keys[slots] = self.rope(project("k"), positions)
            values[slots] = project("v")
            attended = self.attention(query, keys, values, pages, positions, self.page_size)
            x = x + F.linear(attended.flatten(1), weight("self_attn.o_proj"))
            h = self.norm(x, weight("post_attention_layernorm"))
            gate = F.silu(F.linear(h, weight("mlp.gate_proj")))
            x = x + F.linear(gate * F.linear(h, weight("mlp.up_proj")), weight("mlp.down_proj"))
        h = self.norm(x, self.weights["model.norm.weight"])
        return F.linear(h, self.weights.get("lm_head.weight", self.weights["model.embed_tokens.weight"]))

    def batch(self, tokens, positions, pages):
        device = self.device
        width = max(map(len, pages))
        padded = [p + [0] * (width - len(p)) for p in pages]
        inputs = [torch.tensor(v, dtype=torch.long, device=device) for v in (tokens, positions, padded)]
        return self.forward(*inputs)
