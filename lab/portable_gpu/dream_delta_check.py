"""Audit a two-thread GDN trace without trusting the producer's aggregates."""


def _need(ok, what):
    if not ok:
        raise ValueError(f"GDN profile: {what}")


def profile(nodes, width, streams, start, end):
    """Sum wall spans, per-thread intervals and unoccupied time at their edges."""
    _need(
        all(type(x) is int for x in (width, streams, start, end))
        and width in (26, 55)
        and streams in (1, 2)
        and 0 <= start < end
        and type(nodes) is list
        and len(nodes) == 18,
        "call",
    )
    stride = 2 * streams
    chunks = [((1 << stride) - 1) << (i * stride) for i in range(8)]
    all_heads = (1 << (16 * streams)) - 1
    span = cpu = busy = sync = skew = entry_gap = count = 0
    previous = start - 1
    for layer, threads in enumerate(nodes):
        _need(type(threads) is list and len(threads) == 2, "thread count")
        seen = 0
        for ith, row in enumerate(threads):
            _need(
                type(row) is list
                and len(row) == 14
                and all(type(v) is int for v in row)
                and row[:8] == [ith, layer, 128, 16, width, streams, 1, 1],
                "thread or geometry",
            )
            entry, ready, done, runtime, mask, n = row[8:]
            _need(
                previous < entry < ready < done <= end, "thread clock or outer barrier"
            )
            _need(0 < runtime <= done - ready + 5000, "thread CPU clock")
            # A matching popcount alone would allow exchanging individual heads.
            owned = [bits for bits in chunks if bits & mask]
            _need(
                mask == sum(owned)
                and chunks[ith] in owned
                and len(owned) == n
                and not seen & mask,
                "chunk ownership",
            )
            seen |= mask
            cpu += runtime
            busy += done - ready
            sync += ready - entry
            count += n
        _need(seen == all_heads, "missing heads")
        a, b = threads
        _need(max(a[8], b[8]) < min(a[9], b[9]), "inner barrier")
        previous = max(a[10], b[10])
        span += previous - min(a[8], b[8])
        skew += abs(a[10] - b[10])
        entry_gap += abs(a[8] - b[8])
    _need(2 * span == busy + sync + skew + entry_gap, "span decomposition")
    return {
        "span_ns": span,
        "cpu_ns": cpu,
        "busy_ns": busy,
        "sync_ns": sync,
        "skew_ns": skew,
        "entry_ns": entry_gap,
        "chunks": count,
    }
