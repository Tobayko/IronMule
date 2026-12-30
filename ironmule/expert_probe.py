"""Interventions on the number of threads that ask for the next Q4 tile.

All results concern instruction operands, with an explicit sensitivity
bound on duplicate metadata accesses. These counts carry no GPU reward.
"""

from fractions import Fraction

from . import expert_tiles as tiles
from .trial_history import require

PAIR = tiles.Strategy("suffix", 2, 1)


def _cost(model):
    return sum(model[k] for k in ("packed", "header", "right", "ids"))


def _matching(counts, split):
    """Second construction: sorted expert intervals, without a descriptor table."""
    g = paired = extra = 0
    for cnt in counts:
        full, tail = divmod(cnt, 8)
        m = full + int(tail > 0)
        g += m
        # The rightmost complete group may have a short member.
        paired += m // 2
        if m >= 2:
            extra += 16 * (m // 2) - ((8 - tail) if tail else 0)
    n = sum(counts) // 8
    return {
        "occupied": g,
        "groups": paired,
        "descriptors": n + 256,
        "regrouped": 2 * paired,
        "packed": 8 * (g - paired) * 128 * 128 * 8,
        "right": 8 * (8 * n + extra) * 288 * 8,
        "ids": 8 * (8 * n + extra) * 4,
        "writes": 8 * n * 512 * 4,
        "header": 8 * g * 256 * 8 * 16,
        "lookups": 8 * (n + 256 + 2 * g),
        "metadata": 8 * (n + 256 + 2 * g) * 16 * 256,
        "additional_columns": extra,
        "additional_lookups": 16 * g,
        "lane_charge": (split["metadata"] - 8 * (n + 256) * 16 * 256),
    }


def analyze(counts: tiles.Histogram):
    base = tiles.charge(counts, tiles.BASE)
    shared = tiles.charge(counts, PAIR)
    check = _matching(counts, shared)
    require(all(v == shared[k] for k, v in check.items() if k in shared))
    require(
        base["reads"] == _cost(base) + base["metadata"]
        and shared["reads"] == _cost(shared) + shared["metadata"]
    )
    require(base["header"] == shared["header"] and base["writes"] == shared["writes"])
    lane = check["additional_lookups"] * 16 * tiles.THREADS
    leader = check["additional_lookups"] * 16 * tiles.WARPS
    require(lane == check["lane_charge"] == leader * 32)
    operands = _cost(base) - _cost(shared)
    no_probe = base["reads"]
    arms = {
        "no_probe": no_probe,
        "all_single": no_probe + lane,
        "leader_single": no_probe + leader,
        "all_pair": no_probe + lane - operands,
        "leader_pair": no_probe + leader - operands,
    }
    net = no_probe - arms["leader_pair"]
    interaction = (arms["leader_pair"] - arms["all_pair"]) - (
        arms["leader_single"] - arms["all_single"]
    )
    require(arms["all_pair"] == shared["reads"] and interaction == 0)
    # If each uniform address already costs one transaction per warp, both
    # probes incur the same charge. This is not a cache or DRAM simulation.
    uniform_base = _cost(base) + base["metadata"] // 32
    uniform_pair = _cost(shared) + shared["metadata"] // 32
    require(uniform_base - uniform_pair == net)
    benefits = {
        k: base[k] - shared[k] for k in ("packed", "header", "right", "ids", "writes")
    }
    require(sum(benefits.values()) == operands and net == operands - leader)
    return {
        "calls": tiles.GRID_Y * (tiles.size(counts) + tiles.N_EXPERTS),
        "active": base["occupied"],
        "groups": shared["groups"],
        "right_extra_columns": check["additional_columns"],
        "arms": arms,
        "changes_in_bytes_saved": benefits,
        "probe_charges": [lane, leader],
        "metadata_interaction": interaction,
        "uniform_probe_advantage": 0,
        "uniform_reads": [uniform_base, uniform_pair],
        "operand_saving": operands,
        "saved": net,
        "writes": base["writes"],
        "shuffle_warp_instructions": base["occupied"] * tiles.GRID_Y * tiles.WARPS,
        "status": "less" if net > 0 else "more" if net < 0 else "same",
    }


def summary(rows):
    """Aggregate once per unique map. A single loss stays a veto."""
    require(type(rows) is list and 1 <= len(rows) <= 256)
    unique = {}
    for counts in rows:
        tiles.size(counts)
        if counts not in unique:
            unique[counts] = analyze(counts)
    items = list(unique.values())
    original = sum(x["arms"]["no_probe"] for x in items)
    new = sum(x["arms"]["leader_pair"] for x in items)
    worst = min(Fraction(x["saved"], x["arms"]["no_probe"]) for x in items)
    losers = [i for i, x in enumerate(items) if x["saved"] <= 0]
    return {
        "unique": len(items),
        "observations": len(rows),
        "indices": [list(unique).index(c) for c in rows],
        "worst": [worst.numerator, worst.denominator],
        "original": original,
        "proposed": new,
        "saved": original - new,
        "losses_or_ties": losers,
        "all_lower": not losers,
        "data": items,
        "scope": "static_input_requests",
        "device": False,
        "elapsed": None,
        "ttft": None,
        "throughput": None,
        "adopt": False,
    }
