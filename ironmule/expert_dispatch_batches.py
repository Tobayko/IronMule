"""Stable bounded packetization for offline compact expert dispatch.

A reader invocation has just one audited image. Partitioning must not
change any label, detach a partner or drop an idle physical slot.
"""

from collections import Counter

from .expert_compact_carry import mode
from .expert_transfer import require

IMAGES = ("single", "fold", "pair")
LIMIT = 12


def partition(widths):
    """Emit the original case indices, including all empty cases."""
    require(type(widths) is tuple and 0 < len(widths) <= 512)
    buckets = {k: [] for k in IMAGES}
    for i, w in enumerate(widths):
        buckets[mode(w, False)].append(i)
    for name, bucket in buckets.items():
        for i in range(0, len(bucket), LIMIT):
            yield name, tuple(bucket[i : i + LIMIT])


def expected(hist):
    """Compute each invocation's length from the histogram alone."""
    require(
        type(hist) in (tuple, list)
        and len(hist) == 17
        and all(type(n) is int and n >= 0 for n in hist)
        and 0 < sum(hist) <= 512
    )
    counts = (hist[0] + sum(hist[3:9]), hist[1] + hist[2], sum(hist[9:]))
    return tuple(
        (name, min(LIMIT, count - i))
        for name, count in zip(IMAGES, counts, strict=True)
        for i in range(0, count, LIMIT)
    )


def reconcile(widths, batches):
    """Independent inverse check, including monotone order within a path."""
    require(
        type(widths) is tuple
        and type(batches) is tuple
        and all(type(n) is int and 0 <= n <= 16 for n in widths)
    )
    hist = Counter(widths)
    target = expected([hist[i] for i in range(17)])
    require(len(target) == len(batches))
    seen = set()
    last = {k: -1 for k in IMAGES}
    for (name, indices), (mode_, size) in zip(batches, target, strict=True):
        require(name == mode_ and type(indices) is tuple and len(indices) == size)
        for i in indices:
            require(type(i) is int and i not in seen and last[name] < i < len(widths))
            w = widths[i]
            require((name == "fold") == (w in (1, 2)) and (name == "pair") == (w > 8))
            last[name] = i
            seen.add(i)
    require(seen == set(range(len(widths))))
    return sum(8 if w <= 8 else 16 for w in widths)
