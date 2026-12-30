"""Which archived 35B prompt markers expose each matrix specialization?"""

import json
from itertools import combinations

from ironmule import window_exposure as exposure
from ironmule._experience_store import encode, sha

from . import dream_ds230 as stage
from .dream_match import need

ROLES = ("q4_j8", "q4_j16", "q5_j8", "q5_j16")
SOURCE = stage.observed
SEEDS = ("44021", "44117")
PROTOCOL = "736677b90a9a63d14fbd4c9d3d243ed99c5b8fc80a9289e119752b311f6ab16b"


def paired_shape(lengths, shape, wanted):
    """Two output positions and an unambiguous multiset of lengths."""
    need(
        type(lengths) is list
        and 2 <= len(lengths) <= 16
        and all(type(x) is int and x > 0 for x in lengths)
        and all(type(shape[k]) is int for k in ("decode", "prompt", "logits"))
        and shape["decode"] == 0
        and shape["logits"] == 2
        and shape["prompt"] == sum(wanted)
        and {
            tuple(sorted(v))
            for v in combinations(lengths, 2)
            if sum(v) == shape["prompt"]
        }
        == {wanted},
        "ambiguous prompt pair",
    )


def rebuild(raw):
    need(
        sha(raw["scope437.md"]) == PROTOCOL
        and all(sha(raw[k]) == stage.history.PINS[k] for k in stage.FILES),
        "changed input slice",
    )
    waves = SOURCE.reader.cov.routes._reference(raw["reference.json"])["waves"]
    rows = json.loads(raw["profile189.json"])
    SOURCE.reconcile(rows, raw)
    expected = {
        (name, i): shape["prompt"]
        for name, w in waves.items()
        for i, shape in enumerate(SOURCE.reader.cov.trace.calls(w))
        if shape["prompt"]
    }
    counts = {110: 0, 298: 0}
    for w in waves.values():
        for shape in SOURCE.reader.cov.trace.calls(w):
            size = shape["prompt"]
            if size in counts:
                paired_shape(w["lengths"], shape, (size // 2, size // 2))
                counts[size] += 1
    need(counts == {110: 12, 298: 6}, "different descriptor populations")
    samples = {k: [] for k in SEEDS}
    for r in rows:
        key = r["label"], r["index"]
        seed, workload = r["label"].split("-", 1)
        n = waves[key[0]]["width"]
        need(
            seed in SEEDS and expected.pop(key, None) == r["width"] and n in (8, 16),
            "unseen marker",
        )
        clocks = stage.partition([r])
        totals = clocks["ns"]
        values = tuple(
            totals[name[:2] + "_matrix"] if int(name[4:]) == n else 0 for name in ROLES
        )
        other = sum(v for k, v in totals.items() if not k.endswith("_matrix"))
        point = exposure.Window(
            f"{key[0]}/{key[1]}", workload, r["span_ns"], values, other
        )
        samples[seed].append(point)
    need(
        not expected and all(len(k) == 38 for k in samples.values()),
        "missing prompt marker",
    )
    return rows, tuple(exposure.Panel(ROLES, tuple(samples[k])) for k in SEEDS)


def analyze(raw):
    rows, (first, second) = rebuild(raw)
    panel = exposure.Panel(ROLES, first.windows + second.windows)
    widths = {f"{row['label']}/{row['index']}": row["width"] for row in rows}
    paired = exposure.Panel(
        ROLES, tuple(w for w in panel.windows if widths[w.key] == 110)
    )
    both = panel.summarize(ROLES)
    need(
        both["markers"] == both["exposed"] == 76
        and paired.summarize(("q4_j8",))["exposed"] == len(paired.windows) == 12,
        "incomplete case coverage",
    )
    return {
        "schema": "ironmule.specialization-coverage/1",
        "protocol": PROTOCOL,
        "retrospective": True,
        "profile": SOURCE.reader.cov.PROFILE,
        "roles": list(ROLES),
        "first_seed": SEEDS[0],
        "second_seed": SEEDS[1],
        "exposures": {k: panel.summarize((k,)) for k in ROLES},
        "all_matrix": both,
        "paired_55": paired.summarize(("q4_j8",)),
        "unique_length_pairs": [[55, 55, 12], [149, 149, 6]],
        "q4_both_widths": panel.summarize(ROLES[:2]),
        "priority": {
            key: first.replay(second, count, fixed=fixed)
            for key, count, fixed in (
                ("one", 1, ()),
                ("two", 2, ()),
                ("add_to_q4_j8", 2, ("q4_j8",)),
            )
        },
        "equal_total_q4_j16_over_q5_j8": panel.break_even("q4_j16", "q5_j8"),
        "prompt_markers": len(rows),
        "expert_pairs": len(rows) * 39,
        "windows": sha(encode(rows)),
        "activation_allowed": False,
        "training_updates": 0,
        "g2": False,
        "launch_authorized": False,
        "replacement_dispatches": None,
        "ttft_effect": None,
        "critical_path": None,
        "service_gain": None,
        "predicted_time_ns": None,
    }
