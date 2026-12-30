"""Exact expected search curves for uniformly shuffled finite menus.

Only successes earn utility. Every query consumes its own measured time.
Pay any shared setup once, even if all responses were rejected. A fixed
policy may stop after one trial and leave unused slots.
"""

from math import comb, fsum

from .trial_forecast import MAX_ARMS, Result
from .trial_history import integer, require


def _check(menu, setup):
    require(
        type(menu) is tuple
        and 1 <= len(menu) <= MAX_ARMS
        and all(type(v) is Result for v in menu)
        and len({r.domain for r in menu}) == 1
        and len({r.proposal.source for r in menu})
        == len({r.image for r in menu})
        == len(menu)
        and integer(setup, 0, 2**60)
    )


def measured(menu, setup, indices):
    """Stop-at-first costs and the complete best-so-far curve are distinct."""
    _check(menu, setup)
    n = len(menu)
    require(
        type(indices) is tuple
        and len(indices) in (1, n)
        and all(integer(j, 0, n - 1) for j in indices)
        and len(set(indices)) == len(indices)
    )
    best = 0
    elapsed = setup
    first = None
    duration = 0
    out = []
    for i in range(1, n + 1):
        if i <= len(indices):
            r = menu[indices[i - 1]]
            elapsed += r.elapsed_ns
            best = max(best, r.utility)
            if r.passed and first is None:
                first = i
                duration = elapsed
        used = min(i, len(indices))
        out.append(
            {
                "hit": int(first is not None),
                "best": best,
                "used": used,
                "first": first or 0,
                "elapsed": elapsed,
                "on_hit_ns": duration,
                "until_ns": duration or elapsed,
                "until": first or used,
            }
        )
    return out


def uniform(menu, setup):
    """Average over all permutations without constructing n! paths.

    At draw k each k-subset is equiprobable. The best member of a subset
    is counted once, including ties. Conditional on first success at k,
    the first k-1 members are failures and the kth is a uniform success.
    """
    _check(menu, setup)
    n = len(menu)
    wins = [r.elapsed_ns for r in menu if r.passed]
    losses = [r.elapsed_ns for r in menu if not r.passed]
    h = len(wins)
    win_mean = sum(wins) / max(1, h)
    fail_mean = sum(losses) / max(1, len(losses))
    ordered = sorted(r.utility for r in menu)
    first = []
    duration = []
    out = []
    for k in range(1, n + 1):
        none = comb(n - h, k) / comb(n, k)
        prob = comb(n - k, h - 1) / comb(n, h) if h else 0.0
        first.append(prob * k)
        duration.append(prob * (setup + (k - 1) * fail_mean + win_mean))
        maximum = fsum(x * comb(i, k - 1) for i, x in enumerate(ordered)) / comb(n, k)
        out.append(
            {
                "hit": 1 - none,
                "best": maximum,
                "used": k,
                "first": fsum(first),
                "elapsed": setup + k * (sum(wins) + sum(losses)) / n,
                "on_hit_ns": fsum(duration),
                "until_ns": fsum(duration) + none * (setup + k * fail_mean),
                "until": fsum(first) + none * k,
            }
        )
    return out
