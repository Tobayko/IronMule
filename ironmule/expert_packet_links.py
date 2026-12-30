"""Ablate shared producer addresses when they delay a measured second load."""

from . import expert_packets as packets
from .expert_transfer import require


def links(layout):
    plain = packets.discover(layout, False, False)
    shared = packets.discover(layout, False, True)
    n = len(plain) // 2
    require(
        plain[:n] == shared[:n]
        and all(
            p.half == 0 and p.row == i and p.offset == layout.width
            for i, p in enumerate(shared[n:])
        )
    )
    return plain, shared, n


def cut(layout, missing):
    plain, shared, n = links(layout)
    require(type(missing) is int and 0 <= missing < 1 << n)
    seq = shared[:n] + tuple(
        (plain if missing & (1 << i) else shared)[i + n] for i in range(n)
    )
    proof = packets.verify(layout, seq)
    require(proof["anchors"] == n + missing.bit_count())
    return proof


def propose(cells, measurements, arms, threshold):
    """Distinguish a missing producer lead from a genuine work increase."""
    require(
        type(threshold) is int
        and threshold > 0
        and type(arms) is list
        and len(set(arms)) == len(arms) > 0
        and set(cells)
        == set(measurements)
        == {str(i) + a for i in range(8) for a in arms}
    )
    idle = {"next": "pause", "grant": False, "service": False, "device": False}
    useful = delayed = alias = 0
    before = []
    for arm in arms:

        def entry(slot, arm=arm):
            return cells[str(slot) + arm]

        old = entry(0)
        new = entry(2)
        steps = measurements["2" + arm]["schedule"]["single"]["steps"]
        require(
            len(steps) == 2
            and new["metrics"]["single_lead"] == min(s["delta"] for s in steps)
            and all(s["delta"] == s["wait"] - s["header"] for s in steps)
        )
        saved = old["metrics"]["single_sites"] - new["metrics"]["single_sites"]
        useful += saved >= threshold and not new["extra"]
        delayed += (
            steps[0]["delta"] >= 24 > steps[1]["delta"]
            and steps[1]["header"] > steps[1]["commit"]
        )
        alias += all(entry(n)["image"] == entry(n + 2)["image"] for n in (1, 5))
        before.append([arm, saved, steps[0]["delta"], steps[1]["delta"]])
    if not useful == delayed == alias == len(arms):
        return idle
    layout = packets.Layout(tile=64)
    _, _, n = links(layout)
    masks = [(1 << n) - 1, 0] + [1 << i for i in range(n)]
    observed = [(False, m) for m in masks[:2]]
    planned = [(h, m) for h in (False, True) for m in masks if (h, m) not in observed]
    return idle | {
        "next": "release_one_link",
        "arms": arms,
        "threshold": threshold,
        "before": before,
        "prior": [list(x) for x in observed],
        "variants": [list(x) for x in planned],
        "proof": {str(m): cut(layout, m) for m in masks},
        "g2": False,
        "ttft": None,
    }
