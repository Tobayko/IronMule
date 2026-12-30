"""Grouped intervention forecasts for the compact Q8 operator study.

The original program schemas keep their exact analysis and replay format.
New identifiers must match the complete, ordered Cartesian product. This
reader cannot change the measured treatment, release gate or active policy.
"""

from dataclasses import asdict
from itertools import product

from . import trial_ablation as base
from ._experience_store import encode, sha
from .trial_evidence import Panel, Study
from .trial_history import digest, require

AXES = ("stage_weights", "cache_offset", "wide")
FORMAT = "compact-factorial-v2"
Target = base.Target


def identifiers(design):
    """Do not infer a treatment from a name, measured label or integer bit alone."""
    require(digest(design))
    return tuple(
        sha(encode((design, i, dict(zip(AXES, values, strict=True)))))
        for i, values in enumerate(product((False, True), repeat=3), 1)
    )


def _matrix(training, targets, design):
    require(
        type(training) is tuple
        and 4 <= len(training) <= 64
        and all(type(p) is Panel for p in training)
    )
    require(
        type(targets) is tuple
        and 2 <= len(targets) <= 64
        and all(type(p) is Target for p in targets)
    )
    ids = identifiers(design)
    require(all(p.programs == ids for p in training))
    require(
        len({r.witness for p in training for r in p.responses}) == 8 * len(training)
    )
    left = tuple(Target(p.task, p.controls) for p in training)
    rows = left + targets
    require(len({v.task.sample for v in rows}) == len(rows))
    require(len({len(v.task.load) for v in rows}) == 1)
    require(set(ids).isdisjoint(x for v in rows for x in v.references))
    require({v.task.group for v in left}.isdisjoint(v.task.group for v in targets))

    def complete(items, minimum):
        groups = {t.task.group for t in items}
        shapes = {t.references for t in items}
        require(
            len(groups) >= minimum
            and len(items) == len(shapes) * len(groups)
            and len({(t.task.group, t.references) for t in items}) == len(items)
        )
        return shapes

    require(complete(left, 4) == complete(targets, 2))
    return left


def _choose(mask, rows):
    """Commit a local model only if its gain survives all training subsets.

    All groups are held out of their own predictions. A single high count
    layer or unstable advantage cannot select the more specific estimator.
    """
    quality = base._quality(rows)
    errors = quality["overall"]["mae"]
    subsets = [
        quality["overall"],
        *quality["per_shape"],
        *quality["per_order"],
        *quality["per_shape_and_order"],
        *quality["drop_one_group"],
    ]
    if all(r["better"] for r in subsets):
        index = 2
    elif all(r["mae"][1] < r["mae"][0] for r in subsets):
        index = 1
    else:
        index = 0
    return {
        "factors": base._names(AXES, mask),
        "mae": errors,
        "index": index,
        "checked_slices": len(subsets),
    }


def freeze(hardware, design, training, targets):
    """Accept targets without timings. The validation responses are unavailable."""
    require(digest(hardware))
    left = _matrix(training, targets, design)
    states = {p.task.sample: base._effects(p) for p in training}
    errors = {i: [] for i in range(1, 8)}
    for t in left:
        actual = states[t.task.sample]
        for q, predictions in base._estimate(left, states, t).items():
            mask, _, _, direction = q
            diff = tuple(abs(float(actual[q][1]) - v) for v in predictions)
            errors[mask].append(
                (t.task.sample, t.task.group, t.references, direction, diff)
            )
    return {
        "version": FORMAT,
        "hardware": hardware,
        "design": design,
        "axes": list(AXES),
        "methods": list(base.MODELS),
        "preference": {str(k): _choose(k, v) for k, v in errors.items()},
        "training": sha(encode([asdict(p) for p in training])),
        "targets": sha(encode([asdict(t) for t in targets])),
        "forecast": [
            [[*q, *v] for q, v in base._estimate(left, states, t).items()]
            for t in targets
        ],
        "activation_allowed": False,
    }


def prepare(study):
    require(type(study) is Study)
    if study.training[0].programs != identifiers(study.design):
        return base.prepare(study)
    return freeze(
        study.hardware,
        study.design,
        study.training,
        tuple(Target(p.task, p.controls) for p in study.validation),
    )


def evaluate(study, plan, expected):
    require(
        type(study) is Study
        and type(plan) is dict
        and digest(expected)
        and sha(encode(plan)) == expected
    )
    if study.training[0].programs != identifiers(study.design):
        return base.evaluate(study, plan, expected)
    require(encode(prepare(study)) == encode(plan))
    training, raw = base._phase(study.training, None)
    forward, held = base._phase(study.validation, plan)
    effects = {}
    for mask, selection in plan["preference"].items():
        left, right = training[mask], forward[mask]
        rows = left["groups_by_order"] + right["groups_by_order"]
        direction = "unresolved"
        for sign in ("positive", "negative"):
            if all(row[sign + "_groups"] == row["groups"] for row in rows):
                direction = "repeated_" + sign + "_groups"
        effects[mask] = {
            "factors": selection["factors"],
            "classification": direction,
            "forecaster": base.MODELS[selection["index"]],
            "training_mae": selection["mae"],
            "training": left,
            "validation": right,
        }
    panels = study.training + study.validation
    traces = {"training": raw, "validation": held}
    return {
        "version": FORMAT,
        "scope": "isolated_cpu_factorial",
        "plan": expected,
        "study": sha(study.dump()),
        "model": study.model,
        "hardware": study.hardware,
        "parent": study.parent,
        "training_methods": list(base.MODELS),
        "validation_methods": ["zero", "median", "selected"],
        "effects": effects,
        "changes": len(raw) + len(held),
        "trace": sha(encode(traces)),
        "responses": 8 * len(panels),
        "measurement_ns": sum(r.cost for p in panels for r in p.responses),
        "causal_mechanism_established": False,
        "hardware_transfer": False,
        "activation_allowed": False,
        "g2": False,
        "production_updates": 0,
    }, traces
