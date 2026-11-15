import torch


class DecodeGraphs:
    def __init__(self, sizes):
        self.sizes = frozenset(sizes)
        self.entries = {}

    def run(self, forward, inputs):
        size = len(inputs[0])
        if size not in self.entries:
            buffers = tuple(t.clone() for t in inputs)
            stream = torch.cuda.Stream(device=inputs[0].device)
            current = torch.cuda.current_stream(inputs[0].device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                forward(*buffers)
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = forward(*buffers)
            self.entries[size] = buffers, graph, output
        buffers, graph, output = self.entries[size]
        for buffer, value in zip(buffers, inputs):
            buffer.copy_(value)
        graph.replay()
        return output.clone()
