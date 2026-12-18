"""Replay Qwen3 one-token forwards within a single Transformers generate call."""

from contextlib import contextmanager
from functools import wraps


@contextmanager
def graph_decode(model):
    import torch
    from transformers import StaticCache

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    original = base.forward
    stream = torch.cuda.Stream()
    static = {}
    graph = outputs = None
    stats = {"replays": 0}
    warmup = 3

    @wraps(original)
    def forward(*args, **kwargs):
        nonlocal warmup, graph, outputs
        ids = kwargs.get("input_ids")
        if args or ids is None or ids.shape[1] != 1:
            return original(*args, **kwargs)
        if not isinstance(kwargs.get("past_key_values"), StaticCache):
            raise ValueError("Graph decode requires a static cache")
        if warmup:
            warmup -= 1
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                result = original(**kwargs)
            torch.cuda.current_stream().wait_stream(stream)
            return result
        if graph is None:
            # The cache advances in place. Token, position and mask tensors need fixed addresses.
            for name, value in kwargs.items():
                if isinstance(value, torch.Tensor):
                    static[name] = value.clone()
                elif isinstance(value, dict):
                    static[name] = {key: tensor.clone() for key, tensor in value.items()}
                else:
                    static[name] = value
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                outputs = original(**static)
        else:
            if kwargs.keys() != static.keys():
                raise ValueError("Forward signature changed during graph replay")
            for name, value in kwargs.items():
                target = static[name]
                if isinstance(value, torch.Tensor):
                    copy_input(target, value)
                elif isinstance(value, dict):
                    if target.keys() != value.keys():
                        raise ValueError("Mask keys changed during graph replay")
                    for key, tensor in value.items():
                        copy_input(target[key], tensor)
                elif target is not value and target != value:
                    raise ValueError(f"Forward argument changed during graph replay: {name}")
        graph.replay()
        stats["replays"] += 1
        return outputs

    base.forward = forward
    try:
        yield stats
    finally:
        base.forward = original


def copy_input(target, value):
    if target.shape != value.shape or target.dtype != value.dtype or target.device != value.device:
        raise ValueError("Input metadata changed during graph replay")
    target.copy_(value)
