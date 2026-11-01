import ctypes
from pathlib import Path
import sys

import torch


def library_path(name):
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    return Path(__file__).resolve().parents[1] / "build" / f"lib{name}{suffix}"


def cpu_attention(query, keys, values, pages, positions, page_size):
    if not hasattr(cpu_attention, "function"):
        lib = ctypes.CDLL(str(library_path("servellm")))
        cpu_attention.function = lib.cpu_attention
        cpu_attention.function.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 6
        cpu_attention.function.restype = None
    output = torch.empty_like(query)
    tensors = (query, keys, values, pages, positions, output)
    cpu_attention.function(*(t.data_ptr() for t in tensors), *query.shape[:2],
                           keys.shape[1], query.shape[2], page_size, pages.shape[1])
    return output
