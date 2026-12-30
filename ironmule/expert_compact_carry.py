"""Independent address accounting for the compact Q8 producer.

Only the number of unretained activation packets changes. Deduct
nothing from rank, descriptor, weight or output traffic for padding.
"""

from dataclasses import replace

from . import expert_carry


def mode(width, legacy):
    if (
        type(width) is not int
        or width not in range(17)
        or type(legacy) is not bool
        or (legacy and width > 8)
    ):
        raise ValueError("invalid dispatch")
    if width > 8:
        return "pair"
    if 1 <= width <= 2 and not legacy:
        return "fold"
    return "single"


def predict(n, group, cta, legacy=False, *, incumbent=False):
    if type(incumbent) is not bool:
        raise ValueError("unknown control")
    base = expert_carry.predict(n, group, cta)
    path = mode(group.width, legacy)
    if legacy and group.width and group.first >= 2:
        base = replace(base, descriptor=base.descriptor + 256)
    if path != "fold" or incumbent:
        return base
    # Vector counts before wrapping in slab zero: 17 packets fit
    # before the 272-byte boundary. All other slabs overflow.
    cap = 4
    first = 9 * cap
    active = 9 * group.width
    missed = 17 - 9 * group.low
    if missed > 0:
        first -= min(active, missed) + 9 * (cap - group.width)
    return replace(base, activation=first + 15 * 9 * cap)
