"""Which constraints identify the arithmetic within the finite grammar?"""

from itertools import combinations, product

from . import dream_exact222 as synth
from .dream_match import need


def contribution(report, witness):
    """Exact subset analysis. Never drop a safety check or alter a selection."""
    names = tuple(synth.specs(witness))
    rejected = report["eliminated"]
    accepted = tuple(report["rules"][k] for k in synth.RULES)
    universe = set(product((32, 64, 128, 256), *([(False, True)] * 4)))
    bad = {tuple(rule): frozenset(reasons) for rule, reasons in rejected}
    need(
        len(rejected) == len(bad) == 63
        and set(bad) == universe - {accepted}
        and all(reasons and reasons <= set(names) for reasons in bad.values()),
        "incomplete hypothesis table",
    )

    def remaining(subset):
        return 1 + sum(not failed.intersection(subset) for failed in bad.values())

    rows = []
    for n in range(len(names) + 1):
        for subset in combinations(names, n):
            count = remaining(subset)
            rows.append(
                {
                    "constraints": list(subset),
                    "consistent": count,
                    "minimal": count == 1
                    and all(remaining(set(subset) - {k}) > 1 for k in subset),
                }
            )
    return {
        "subsets": rows,
        "eliminated_alone": {k: len(universe) - remaining({k}) for k in names},
        "remaining_without": {k: remaining(set(names) - {k}) for k in names},
        "minimal_sets": [r["constraints"] for r in rows if r["minimal"]],
        "scope": "post_hoc_fixed_arithmetic_grammar",
        "drop_checks": False,
        "search_superiority": False,
    }
