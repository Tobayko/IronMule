"""Static path lengths for one fixed reduction and an acyclic write-back.

A conditional branch can be taken or skipped independently. This gives
a control-flow bound on a single lane, not dynamic issue or latency.
Diverging warps need separate counters. The common dispatch is measured
only through the input to the final mode choice, then charged once.
"""

from .expert_transfer import require


def lengths(edges):
    """Vertex i costs one instruction, len(edges) is a zero-cost sink."""
    require(type(edges) is tuple and 0 < len(edges) <= 4096)
    count = len(edges)
    shortest = [0] * (count + 1)
    longest = shortest.copy()
    for i in reversed(range(count)):
        row = edges[i]
        require(type(row) is tuple and len(row) in (1, 2))
        require(all(type(j) is int and i < j <= count for j in row))
        require(len(set(row)) == len(row))
        shortest[i] = 1 + min(shortest[j] for j in row)
        longest[i] = 1 + max(longest[j] for j in row)
    return shortest[0], longest[0]


def profile(prefix, setup, sites, cycles, tail):
    require(
        all(type(i) is int and 0 < i <= 4096 for i in (setup, sites, cycles))
        and sites >= 2
    )
    a, b = lengths(prefix)
    c, d = lengths(tail)
    # The final back edge is skipped when the conditional call is taken.
    work = cycles * sites - 1
    return {
        "entry": [a, b],
        "setup": setup,
        "reduction": work,
        "completion": [c, d],
        "min_path": a + setup + work + c,
        "max_path": b + setup + work + d,
    }
