"""Join a tagged J=8 expert table to its stable token/rank permutation.

This is a private validation path. None of the ordered token ranks or
packed input values are suitable for the experience journal.
"""

from dataclasses import dataclass
from struct import Struct

from . import expert_table, expert_tiles
from ._experience_store import sha


def _check(value):
    if not value:
        raise ValueError("unverified expert assignment")


@dataclass(frozen=True, slots=True)
class Group:
    """One reader group, in table order, with zero or one secondary slot."""

    expert: int
    low: int
    first: int
    second: int | None
    labels: tuple[int, ...]

    @property
    def width(self):
        return len(self.labels)

    @property
    def slots(self):
        return (self.first,) if self.second is None else (self.first, self.second)


def bind(
    routes, permutation, table, layout, *, expected_ids, expected_order, expected_table
):
    """Refuse even a self-consistent reordering inside the same expert.

    The first map gives each original rank's sorted offset. The second
    gives the original rank for each offset. The table indexes offsets.
    """
    hist = expert_tiles.from_ranks(routes)
    n = expert_tiles.size(hist)
    _check(
        2 <= n <= 256
        and layout is not None
        and sha(routes) == expected_ids
        and type(permutation) is bytes
        and len(permutation) == 64 * n
        and sha(permutation) == expected_order
    )
    columns = 8 * n
    vector = Struct(f"<{columns}I")
    reverse = vector.unpack_from(permutation)
    labels = vector.unpack_from(permutation, vector.size)
    last = (-1, -1)
    for position, label in enumerate(labels):
        _check(label < columns and reverse[label] == position)
        key = (routes[label], label)
        _check(last < key)
        last = key

    codes = expert_table.verify(
        hist, table, layout=layout, expected_sha256=expected_table
    )
    physical = tuple(expert_table.ROW.iter_unpack(table))
    starts = {(e, lo): i for i, (e, lo, hi, _) in enumerate(physical) if hi > lo}
    groups = []
    slots = set()
    ranks = set()
    for i, ((expert, low, high, _), mode) in enumerate(
        zip(physical, codes, strict=True)
    ):
        if mode > 8:
            continue
        second = None
        if mode > 0:
            second = starts.get((expert, high))
            _check(
                second is not None
                and second != i
                and high == low + 8
                and codes[second] == 8 + mode
            )
            _check(physical[second][:3] == (expert, high, high + mode))
            high += mode
        group = Group(expert, low, i, second, labels[low:high])
        _check(
            group.width == high - low
            and (mode == -1) == (not group.width)
            and (group.width > 8) == (second is not None)
            and len({j // 8 for j in group.labels}) == group.width
            and all(routes[j] == expert for j in group.labels)
            and slots.isdisjoint(group.slots)
            and ranks.isdisjoint(group.labels)
        )
        slots.update(group.slots)
        ranks.update(group.labels)
        groups.append(group)
    _check(slots == set(range(n + 256)) and ranks == set(range(columns)))
    return tuple(groups)
