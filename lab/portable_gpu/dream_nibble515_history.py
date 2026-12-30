"""Reproduce the exact historical structural training set. No test features."""

from ironmule import warp_replay
from ironmule.expert_transfer import Action, Label, require

from . import dream_lanes497_gate as screen
from . import dream_lanes502_gate as gate


def historical(entries, first, checks, published):
    original, labels = screen.panel(entries)
    require(original == first and len(labels) == 62)
    timing = checks["all"]
    results = gate.refine(labels, timing)
    extra = {
        row.program.key: sorted(set(row.veto) - set(initial.veto))
        for initial, row in zip(labels, results, strict=True)
        if row.veto != initial.veto
    }
    require(
        extra
        == checks["extra"]
        == published["extra"]
        == {"sgb": ["late_single"], "pg9": ["late_pair"], "pgb": ["late_single"]}
    )
    require(gate.choose(results, timing) == checks["shortlist"])
    output = []
    for paired, ref in ((False, "sw0"), (True, "pw0")):
        base = entries[ref]
        routes = ("single", "pair")[: 1 + int(paired)]
        chosen = [v for v in results if v.program.paired == paired]
        require(tuple(row.program for row in chosen) == warp_replay.menu(paired))
        for row in chosen:
            require(
                row.base == (708, 722)[: len(routes)]
                and set(timing[row.program.key]) == set(routes)
            )
            margin = tuple(
                timing[row.program.key][r]["lead"] - timing[ref][r]["lead"]
                for r in routes
            )
            output.append(
                Label(
                    Action(row.program, "legacy"),
                    row.code,
                    row.changes,
                    row.registers - base["registers"],
                    margin,
                    row.veto,
                )
            )
    require(len({x.code for x in output}) == 62)
    return tuple(output)
