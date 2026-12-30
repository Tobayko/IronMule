"""Predict the complete fold-page counters for every physically filled width.

The first two widths check the derivation. No reply from an extended
implementation is consulted. Dynamic address carries require the descriptor.
"""

from collections import Counter

from ironmule import expert_tile_capacity as capacity
from ironmule._experience_store import encode, sha

from . import dream_tensor632_full as baseline
from . import dream_tensor640_registry as registry
from .dream_match import need
from .dream_pairs494_counters import same

stats = registry.fore.stats
codes = stats.codes
FIELDS = registry.fore.FIELDS
ID = (55, 203)
EXIT = 720
RESULT = (721, 722, 724, 726, *range(728, 735), *range(772, 787))
PAGES = stats.ir.VIEW["fold"]


def stage():
    variant = baseline.coder.Variant(int(baseline.WINNER))
    layout = variant.src.src.layout
    need(layout.wire() == [4, 0, 4, 0], "unsupported packet mapping")
    return layout


def dynamic(width):
    need(type(width) is int and 1 <= width <= 4, "overfilled compact stage")
    # Threads that leave before the GLU have no later output.
    columns = [t % 4 for t in range(256)]
    output = [i for i, j in enumerate(columns) if j < width]
    inactive = [i for i, j in enumerate(columns) if j >= width]

    def cost(lanes):
        return 1, len(lanes), len({i // 32 for i in lanes}), 8

    return {
        **dict.fromkeys(ID, cost(range(width))),
        EXIT: cost(inactive),
        **dict.fromkeys(RESULT, cost(output)),
    }


def predict(table, width):
    """Reuse static sites, reconstruct all width-dependent ones by ownership."""
    mapping = stage()
    capacity.certificate(mapping, width)
    record = dynamic(width)
    old = dynamic(1)
    head, tail = table["single", 1, 0]
    note = head + bytes(codes.CARRIES.size) + tail
    count = list(stats.SITE.iter_unpack(note[stats.HEADER.size :]))
    need(
        len(count) == PAGES
        and len(record) == 29
        and all(count[i] == v for i, v in old.items()),
        "incomplete site census",
    )
    *values, mask, delay = stats.HEADER.unpack_from(note)
    need(
        not delay
        and values[4:6] == [1, 1]
        and values[9] == 432
        and values[17:19] == [64, 64],
        "wrong compact baseline",
    )
    for pos, value in record.items():
        count[pos] = value
    values[4:6] = [width] * 2
    values[9] = 144 * (mapping.capacity - width)
    values[17:19] = [64 * width] * 2
    values[28] = sum(row[1] for row in count)
    coverage = sum(1 << i for i, row in enumerate(count) if row[1])
    need(
        (int.from_bytes(mask, "little") ^ coverage)
        == ((1 << EXIT) if width == 4 else 0),
        "unexpected predicate effect",
    )
    out = stats.HEADER.pack(
        *values, coverage.to_bytes(len(mask), "little"), 0
    ) + b"".join(stats.SITE.pack(*r) for r in count)
    price = stats.prior.cost(out, PAGES)
    signature = (out[: codes.START], out[codes.STOP :])
    if width <= 2:
        need(signature == table["single", width, 0], "fitted prediction misses control")
    return signature, {k: 8 * v for k, v in price.items()}


def propose(table, calibration):
    control = registry.fore.prices(table, calibration)
    estimated = {}
    data = {}
    for width in range(1, 5):
        sig, price = predict(table, width)
        if width <= 2:
            same(price, control[width])
        old = control[width]
        need(
            price["global_input"] == old["global_input"]
            and price["global_output"] == old["global_output"]
            and all(price[k] <= old[k] for k in FIELDS),
            "unacceptable cost",
        )
        if width > 2:
            need(
                price["issued"] < old["issued"]
                and price["shared_read"] < old["shared_read"]
                and price["shared_write"] < old["shared_write"],
                "no improvement",
            )
        estimated[width] = price
        data[str(width)] = {
            "counters": price,
            "changes": {k: price[k] - old[k] for k in FIELDS},
            "fp32_fma": 524288,
            "mma": 131072,
            "signature": [sha(p) for p in sig],
            "certificate": capacity.certificate(stage(), width),
        }
    return estimated, data


def decide(table, calibration):
    """Dominance over the complete menu, with no workload frequency input."""
    estimated, data = propose(table, calibration)
    actions = capacity.candidates(stage())
    scores = {}
    for item in actions:
        changed = [w for w in estimated if w > 2 and item.mode(w, False) == "fold"]
        gain = sum(-data[str(w)]["changes"]["issued"] for w in changed)
        scores[str(item.retained)] = {"saving_by_width": gain, "changed": changed}
    chosen = max(
        actions, key=lambda a: (scores[str(a.retained)]["saving_by_width"], -a.retained)
    )
    need(
        all(chosen.mode(w, True) == "single" for w in range(9))
        and all(chosen.mode(w, False) == "pair" for w in range(9, 17)),
        "changed fallback",
    )
    return {
        "bound": chosen.retained,
        "actions": scores,
        "plan": data,
        "old": 2,
        "dispatch_only": True,
        "activation": False,
        "recovery": registry.FORECAST,
        "fit": sha(encode(calibration)),
        "device": False,
        "grant": False,
        "service": False,
    }


def project(rows, decision):
    """Fixed static forecast. Include the same writer and all unchanged groups."""
    count = Counter()
    before = Counter()
    delta = Counter()
    changed = 0
    selected = decision["actions"][str(decision["bound"])]["changed"]
    for row in rows:
        hist = row["widths"]
        need(
            type(hist) is list
            and len(hist) == 17
            and all(type(i) is int and i >= 0 for i in hist),
            "bad map",
        )
        before.update(row["after"])
        changed += int(any(hist[j] for j in selected))
        for j in selected:
            count[j] += hist[j]
            delta.update(
                {k: v * hist[j] for k, v in decision["plan"][str(j)]["changes"].items()}
            )
    need(
        set(before) == set(delta) == set(FIELDS)
        and all(0 <= before[k] + delta[k] <= before[k] for k in before),
        "unexpected cost",
    )
    return {
        "layers": len(rows),
        "changed": changed,
        "groups": count.total(),
        "words": 1024 * sum(k * v for k, v in count.items()),
        "counts": {str(k): v for k, v in count.items()},
        "before": dict(before),
        "change": dict(delta),
    }
