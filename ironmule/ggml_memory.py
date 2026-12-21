"""Per-sequence memory for the recurrent and attention blocks of Qwen3.5."""


def qwen35_memory(layers, attention_bytes, context, *, inner, state, groups, conv):
    """Bound the padded KV capacity and FP32 R/S rows with zero rollback snapshots.

    Budget both memory types per layer because the native metadata API doesn't
    expose the layer mask.
    """
    fields = layers, attention_bytes, context, inner, state, groups, conv
    if any(type(x) is not int or x <= 0 for x in fields):
        raise ValueError("invalid Qwen3.5 memory geometry")
    padded = ((context + 255) // 256) * 256
    history = (conv - 1) * (inner + 2 * groups * state)
    return layers * (attention_bytes * padded + 4 * (history + state * inner))
