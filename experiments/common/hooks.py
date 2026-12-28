"""Scoped hooks for a single forward pass."""

from contextlib import contextmanager


@contextmanager
def output(module, fn):
    handle = module.register_forward_hook(lambda m, x, y: fn(y))
    try:
        yield
    finally:
        handle.remove()


def recurrent(stream, layer):
    return stream.kv.layers[layer].recurrent_states[0]


@contextmanager
def kernel(net, callback):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as model

    func = model.torch_chunk_gated_delta_rule
    index = iter(net.gdn_ids)

    def wrap(*args, **kwargs):
        return callback(next(index), func, *args, **kwargs)

    try:
        model.torch_chunk_gated_delta_rule = wrap
        yield
        assert next(index, None) is None
    finally:
        model.torch_chunk_gated_delta_rule = func
