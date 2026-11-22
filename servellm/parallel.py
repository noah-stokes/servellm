import os

import torch
import torch.distributed as dist


class Parallel:
    def __init__(self, size):
        self.size = size
        self.rank = 0
        if size == 1:
            return
        if int(os.environ.get("WORLD_SIZE", 1)) != size:
            raise ValueError("launch one torchrun process per GPU")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        if not dist.is_initialized():
            dist.init_process_group("nccl")
        self.rank = dist.get_rank()

    def shard(self, name, tensor):
        if self.size == 1:
            return tensor
        projection = name.split(".")[-2]
        if projection in {"q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"}:
            axis = 0
        elif projection in {"o_proj", "down_proj"}:
            axis = 1
        else:
            return tensor
        if tensor.shape[axis] % self.size:
            raise ValueError(f"cannot evenly shard {name}")
        return tensor.chunk(self.size, axis)[self.rank].contiguous()

    def reduce(self, value):
        if self.size > 1:
            dist.all_reduce(value)
        return value

    def share_proposals(self, proposals, count, device):
        if self.size == 1:
            return proposals
        buffer = torch.full((count + 1,), -1, device=device, dtype=torch.long)
        if self.rank == 0 and proposals:
            buffer[:len(proposals)] = torch.tensor(proposals, device=device)
        dist.broadcast(buffer, src=0)
        return [token for token in buffer.tolist() if token >= 0]
