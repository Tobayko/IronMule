"""Reconstruct synthetic tile extents from observed expert labels."""
from __future__ import annotations

TILE = 16
EXPERTS = 256
TOKENS = 298
SLOTS = 2384
SEAMS = SLOTS // TILE


def reconstruct(columns):
    """Return one deterministic feasible tile fixture, with no measured counts implied."""
    if type(columns) is not list or len(columns) != SEAMS + EXPERTS:
        raise ValueError("expected 405 columns")
    seams, tails = columns[:SEAMS], columns[SEAMS:]
    positions = [[] for _ in range(EXPERTS)]
    for index, expert in enumerate(seams):
        if expert is not None:
            if type(expert) is not int or not 0 <= expert < EXPERTS:
                raise ValueError("invalid seam expert")
            positions[expert].append(index)
    for expert, value in enumerate(tails):
        if value is not None and (type(value) is not int or value != expert):
            raise ValueError("invalid expert tail")
    for indices in positions:
        if indices and indices != list(range(indices[0], indices[0] + len(indices))):
            raise ValueError("noncontiguous expert seam")

    # Each expert owns an interval starting at the previous expert's end.
    # After k emitted seam chunks, a live tail has count > k*TILE.
    # The number of seam chunks is ceil((count-gap)/TILE), floored at zero,
    # where gap is the distance from the interval start to its first seam.
    predecessors = [{0: None}]
    for indices, tail in zip(positions, tails, strict=True):
        count = len(indices)
        next_positions = {}
        for start in predecessors[-1]:
            seam = (start + TILE - 1) // TILE
            if count and seam != indices[0]:
                continue
            gap = seam*TILE - start
            low = 0 if not count else (count - 1)*TILE + gap + 1
            high = count*TILE + gap
            if tail is None:
                high = min(high, count*TILE)
            else:
                low = max(low, count*TILE + 1)
            for used in range(low, min(high, TOKENS, SLOTS - start) + 1):
                next_positions.setdefault(start + used, start)
        if not next_positions:
            raise ValueError("infeasible expert routing")
        predecessors.append(next_positions)
    if SLOTS not in predecessors[-1]:
        raise ValueError("infeasible routed slot total")

    fixture = [[0, 0, 0, 0] for _ in range(SEAMS + EXPERTS)]
    end = SLOTS
    for expert in range(EXPERTS - 1, -1, -1):
        start = predecessors[expert+1][end]
        low = start
        for index in positions[expert]:
            high = min(end, low + TILE)
            fixture[index] = [expert, low, high, 0]
            low = high
        fixture[SEAMS + expert] = [expert, low, end, 0]
        end = start
    return fixture
