import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .cuda import reference_attention
from .parallel import Parallel
from .graphs import DecodeGraphs
from .native import cpu_attention


class Decoder:
    def __init__(self, directory, device="cpu", page_size=16, num_pages=128, fused=False, graph_sizes=(), tp_size=1):
        if min(page_size, num_pages, tp_size) < 1:
            raise ValueError("page_size, num_pages and tp_size must be positive")
        if torch.device(device).type not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu or cuda")
        path = Path(directory)
        self.config = c = json.loads((path / "config.json").read_text())
        if c["model_type"] != "llama" or c.get("rope_scaling") or c.get("attention_bias") or c.get("mlp_bias"):
            raise ValueError("expected a bias-free Llama checkpoint with standard RoPE")
        if tp_size > 1 and torch.device(device).type != "cuda":
            raise ValueError("tensor parallelism requires CUDA")
        self.parallel = Parallel(tp_size)
        self.device = torch.device(device)
        self.dtype = torch.float32 if self.device.type == "cpu" else torch.bfloat16
        self.attention = cpu_attention if self.device.type == "cpu" else reference_attention
        self.graphs = DecodeGraphs(graph_sizes)
        if graph_sizes and self.device.type != "cuda":
            raise ValueError("CUDA Graphs require CUDA")
        self.kernels = None
        if fused:
            if self.device.type != "cuda":
                raise ValueError("fused kernels require CUDA")
            from . import kernels
            self.kernels = kernels
            self.attention = kernels.attention
        self.weights = {}
        for shard in sorted(path.glob("*.safetensors")):
            for name, value in load_file(shard).items():
                self.weights[name] = self.parallel.shard(name, value).to(self.device, self.dtype)
        self.qkv_weights = []
        for layer in range(c["num_hidden_layers"]):
            prefix = f"model.layers.{layer}.self_attn."
            shards = [self.weights.pop(prefix + name + "_proj.weight") for name in ("q", "k", "v")]
            self.qkv_weights.append(torch.cat(shards, dim=0))
        self.heads = c["num_attention_heads"]
        self.kv_heads = c.get("num_key_value_heads", self.heads)
        self.width = c.get("head_dim") or c["hidden_size"] // self.heads
        if self.heads < 1 or self.kv_heads < 1 or self.heads % self.kv_heads or self.width % 2:
            raise ValueError("invalid attention configuration")
        if self.heads % tp_size or self.kv_heads % tp_size:
            raise ValueError("attention heads must divide evenly across ranks")
        self.heads //= tp_size
        self.kv_heads //= tp_size
        self.page_size = page_size
        self.num_pages = num_pages
        self.limit = min(page_size * num_pages, c["max_position_embeddings"])
        shape = (c["num_hidden_layers"], 2, num_pages * page_size, self.kv_heads, self.width)
        self.cache = torch.zeros(shape, dtype=self.dtype, device=self.device)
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
            qkv = self.parallel.column_linear(h, self.qkv_weights[layer]).view(len(x), -1, self.width)
            query, key, value = qkv.split([self.heads, self.kv_heads, self.kv_heads], dim=1)
            query = self.rope(query, positions)
            keys[slots] = self.rope(key, positions)
            values[slots] = value
            attended = self.attention(query, keys, values, pages, positions, self.page_size)
            update = self.parallel.row_linear(attended.flatten(1), weight("self_attn.o_proj"))
            norm_weight = weight("post_attention_layernorm")
            gate, up = weight("mlp.gate_proj"), weight("mlp.up_proj")
            if self.kernels:
                x, h = self.kernels.residual_norm(x, update, norm_weight, self.config["rms_norm_eps"])
                hidden = self.kernels.swiglu(h, gate, up)
            else:
                x = x + update
                h = self.norm(x, norm_weight)
                hidden = F.silu(self.parallel.column_linear(h, gate)) * self.parallel.column_linear(h, up)
            x = x + self.parallel.row_linear(hidden, weight("mlp.down_proj"))
        h = self.norm(x, self.weights["model.norm.weight"])
        return F.linear(h, self.weights.get("lm_head.weight", self.weights["model.embed_tokens.weight"]))

    def batch(self, tokens, positions, pages, decode=False):
        device = self.device
        capture = decode and len(tokens) in self.graphs.sizes
        width = (self.limit + self.page_size - 1) // self.page_size if capture else max(map(len, pages))
        padded = [p + [0] * (width - len(p)) for p in pages]
        inputs = [torch.tensor(v, dtype=torch.long, device=device) for v in (tokens, positions, padded)]
        if capture:
            return self.graphs.run(self.forward, inputs)
        return self.forward(*inputs)
