"""Counterfactual grouping analysis. Never label the joined shape as observed."""

from ironmule import expert_tiles
from ironmule._experience_store import encode, sha

from . import dream_pairs480_forecast as forecast
from . import dream_pairs481_verify as scope
from .dream_match import need


def rows_for(case):
    a = scope.LENGTHS[case]
    if len(a) == 1 or a[0] == a[1]:
        return [a]
    return [[min(a)] * 2, [max(a) - min(a)]]


def histograms(frames, items):
    """Only private, byte-verified routes can introduce new histograms."""
    need(
        len(frames) == len(items) == sum(map(len, scope.WIDTHS)) * 3,
        "incomplete capture",
    )
    cases = []
    pos = 0
    for k, widths in enumerate(scope.WIDTHS):
        blocks = []
        for n in widths:
            observed = []
            for layer in range(3):
                key, i, ids, _, _ = items[pos]
                width, stage = frames[pos]
                need(
                    width == n
                    and key == ["forward", pos // 3]
                    and i == layer
                    and sha(ids) == stage["routes"]
                    and len(ids) == 8 * width,
                    "graph binding",
                )
                observed.append(list(expert_tiles.from_ranks(ids)))
                pos += 1
            blocks.append(observed)
        cases.append({"lengths": scope.LENGTHS[k], "blocks": blocks})
    return cases


def _validate(cases):
    need(type(cases) is list and len(cases) == len(scope.WIDTHS), "wrong workload")
    for k, case in enumerate(cases):
        need(
            type(case) is dict
            and set(case) == {"lengths", "blocks"}
            and type(case["blocks"]) is list
            and len(case["blocks"]) == len(scope.WIDTHS[k]),
            "incomplete graph",
        )
        scope.same(case["lengths"], scope.LENGTHS[k])
        scope.same([sum(v) for v in rows_for(k)], scope.WIDTHS[k])
        for block, n in zip(case["blocks"], scope.WIDTHS[k], strict=True):
            need(
                type(block) is list
                and len(block) == 3
                and all(
                    type(row) is list and expert_tiles.size(tuple(row)) == n
                    for row in block
                ),
                "wrong captured layer",
            )


def _aggregate(layers):
    return [
        tuple(sum(col) for col in zip(*parts, strict=True))
        for parts in zip(*layers, strict=True)
    ]


def _score(rows):
    # Count every launched graph and layer for the physical shape, even if
    # a histogram repeats. The independent panel reports duplicate support.
    cards = [forecast.predict(tuple(row)) for row in rows]
    metrics = {
        "base": lambda r: r["traffic"]["base"],
        "groups": lambda r: r["groups"],
        "tg": lambda r: r["savings"]["tg"],
        "wg": lambda r: r["savings"]["wg"],
        "narrow": lambda r: r["narrow_tag_savings"],
    }
    return {key: sum(value(r) for r in cards) for key, value in metrics.items()}


def _ablation(cases, records, k):
    swap, one, two = (16, 17, 18) if k == 4 else (19, 20, 21)
    paired = cases[k]["blocks"]
    reversed_ = cases[swap]["blocks"]
    separate = cases[one]["blocks"] + cases[two]["blocks"]
    refs = records[k]["output"]
    observed = [records[one]["output"][0], records[two]["output"][0]]
    reordered = records[swap]["output"][::-1]
    result = {}
    for name, layers, outputs in (
        ("slot_swap", reversed_, reordered),
        ("separate", separate, observed),
    ):
        l1 = [
            sum(abs(a - b) for a, b in zip(x, y, strict=True))
            for x, y in zip(_aggregate(paired), _aggregate(layers), strict=True)
        ]
        result[name] = {
            "aggregate_histogram_l1": l1,
            "exact_vectors": [x[0] == y[0] for x, y in zip(refs, outputs, strict=True)],
            "exact_tokens": [x[1] == y[1] for x, y in zip(refs, outputs, strict=True)],
            "observed_blocks": [sum(x[0]) // 8 for x in layers],
            "charged": _score([row for part in layers for row in part]),
            "serve": False,
        }
    return result


def compare(cases, records):
    """Evaluate every frozen position. Do not select or refit."""
    _validate(cases)
    need(type(records) is list and len(records) == len(cases), "output coverage")
    for k, record in enumerate(records):
        scope.same(record["lengths"], scope.LENGTHS[k])
        need(
            len(record["output"]) == len(record["lengths"])
            and all(
                len(z) == 2 and all(map(scope.digest, z)) for z in record["output"]
            ),
            "bad outputs",
        )
    rows = []
    primary = []
    calls = []
    joins = []
    for k, case in enumerate(cases):
        blocks = case["blocks"]
        flattened = [tuple(row) for block in blocks for row in block]
        if k < 16:
            rows.extend(flattened)
            if k < 3:
                primary.extend(flattened)
        data = _score(flattened)
        calls.append(
            {
                "shape": case["lengths"],
                "actual": scope.WIDTHS[k],
                "charged": data,
                "role": "check" if k < 16 else "ablation",
            }
        )
        if len(blocks) > 1 and k < 16:
            joined = _score(_aggregate(blocks))
            joins.append(
                {
                    "case": k,
                    "size": sum(case["lengths"]),
                    "hypothetical_only": joined,
                    "overstatement": {
                        key: joined[key] - data[key]
                        for key in ("groups", "tg", "wg", "narrow")
                    },
                }
            )
    assessment = forecast.panel(primary)
    misses = {}
    for label, metric in (
        ("wg", lambda x: x["savings"]["wg"]),
        ("tg", lambda x: x["savings"]["tg"]),
        ("narrow", lambda x: x["narrow_tag_savings"]),
    ):
        misses[label] = [
            i
            for i, j in enumerate(assessment["index"])
            if metric(assessment["data"][j]) <= 0
        ]
    return {
        "source": sha(encode(cases)),
        "primary": assessment,
        "all": forecast.panel(rows),
        "calls": calls,
        "forecast_misses": misses,
        "hypothetical_join": joins,
        "controls": {str(k): _ablation(cases, records, k) for k in (0, 4)},
        "cpu_capture_only": True,
        "time_claim": False,
        "training_examples": 0,
        "device": False,
        "approved": False,
        "g2": False,
    }
