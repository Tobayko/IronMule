"""Matched, signed effects of one change and its interactions.

A panel buys eight complete programs. Each program is measured once per
reference in both orders. Contrasts reuse the same measurements, so their
cost is charged once. Sensitivity to the two observed controls describes
only those controls. It does not bound unknown sources of variation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from itertools import product
from statistics import mean, median

from ._experience_store import encode, sha
from .trial_evidence import ORDERS, Panel, Study
from .trial_history import Conditions, digest, require

AXES = (
    ("favor_activation", "alternate", "unsigned_weight"),
    ("favor_activation", "coarse", "pull"),
)
MODELS = ("zero", "median", "nearest_three")
FORMAT = "matched-factorial-v1"


def identify(design, programs):
    """Factor semantics must be fixed by all eight independent identifiers."""
    require(digest(design) and type(programs) is tuple and len(programs) == 8)
    found = []
    for schema in AXES:
        ids = tuple(
            sha(encode((design, i, dict(zip(schema, v, strict=True)))))
            for i, v in enumerate(product((False, True), repeat=3), 1)
        )
        if ids == programs:
            found.append(schema)
    require(len(found) == 1)
    return found[0]


@dataclass(frozen=True)
class Target:
    task: Conditions
    references: tuple

    def __post_init__(self):
        require(
            type(self.task) is Conditions
            and type(self.references) is tuple
            and 1 <= len(self.references) <= 4
            and all(digest(x) for x in self.references)
            and len(set(self.references)) == len(self.references)
        )


def _corners(mask, base):
    # The binary program index orders all three factors, most significant first.
    return tuple(
        (j, 1 if (mask & ~j).bit_count() % 2 == 0 else -1)
        for j in range(8)
        if j & ~mask == base
    )


def _cells(target):
    for mask in range(1, 8):
        for base in range(8):
            if mask & base:
                continue
            for index in range(len(target.references)):
                for order in range(2):
                    yield mask, base, index, order


def _spans(panel):
    spans = {}
    for i, r in enumerate(panel.responses):
        for j, p in enumerate(r.pairs):
            a, x, aa, y, b, bb = p.operator_ns
            for d, (first, t, last) in enumerate(((a, x, aa), (b, y, bb))):
                spans[i, j, d] = (
                    1 - Fraction(t, min(first, last)),
                    1 - Fraction(t, max(first, last)),
                )
    return spans


def _effects(panel):
    """All matched finite differences. Do not select the better ordering."""
    spans = _spans(panel)
    outcomes = [r.label().success for r in panel.responses]
    rows = {}
    for key in _cells(Target(panel.task, panel.controls)):
        mask, base, ref, d = key
        lower = point = upper = Fraction(0)
        for j, sign in _corners(mask, base):
            low, high = spans[j, ref, d]
            lower += low if sign > 0 else -high
            upper += high if sign > 0 else -low
            point += sign * low
        require(lower <= point <= upper)
        transition = (
            (int(outcomes[base]), int(outcomes[base | mask]))
            if mask.bit_count() == 1
            else None
        )
        rows[key] = (lower, point, upper, transition)
    require(len(rows) == 38 * len(panel.controls))
    return rows


def _matrix(training, targets, design):
    require(
        type(training) is tuple
        and 4 <= len(training) <= 64
        and all(type(p) is Panel for p in training)
    )
    require(
        type(targets) is tuple
        and 2 <= len(targets) <= 64
        and all(type(q) is Target for q in targets)
    )
    programs = training[0].programs
    axes = identify(design, programs)
    require(all(p.programs == programs for p in training))
    left = tuple(Target(p.task, p.controls) for p in training)
    require(
        not {p.task.group for p in left}.intersection(q.task.group for q in targets)
    )
    all_tasks = left + targets
    require(
        len({t.task.sample for t in all_tasks}) == len(all_tasks)
        and len({len(t.task.load) for t in all_tasks}) == 1
    )
    require(
        len({r.witness for p in training for r in p.responses}) == len(training) * 8
    )
    require(all(not set(programs).intersection(t.references) for t in all_tasks))

    # One task per shape in every group. No favorable missing cell may disappear.
    def full(items, n):
        shapes = {x.references for x in items}
        groups = {x.task.group for x in items}
        require(
            len(groups) >= n
            and len(items) == len(shapes) * len(groups)
            and len({(x.references, x.task.group) for x in items}) == len(items)
        )
        return shapes

    require(full(left, 4) == full(targets, 2))
    return axes, left


def _estimate(rows, states, q):
    distances = sorted(
        (
            sum((a - b) ** 2 for a, b in zip(p.task.load, q.task.load, strict=True)),
            p.task.group,
            p.task.sample,
        )
        for p in rows
        if p.references == q.references and p.task.group != q.task.group
    )
    require(len(distances) >= 3)
    samples = [states[k] for _, _, k in distances]
    return {
        key: (
            0.0,
            float(median(x[key][1] for x in samples)),
            float(median(x[key][1] for x in samples[:3])),
        )
        for key in _cells(q)
    }


def _averages(items):
    return [mean(t[j] for t in items) for j in range(3)]


def _names(axes, mask):
    return [name for i, name in enumerate(axes) if mask & (4 >> i)]


def freeze(hardware, design, training, targets):
    """Accept training responses and public target descriptors only."""
    require(digest(hardware))
    axes, left = _matrix(training, targets, design)
    states = {p.task.sample: _effects(p) for p in training}
    errors = {m: [] for m in range(1, 8)}
    for t in left:
        actual = states[t.task.sample]
        predicted = _estimate(left, states, t)
        for mask, bucket in errors.items():
            bucket.append(
                _averages(
                    [
                        [abs(float(actual[q][1]) - v) for v in estimate]
                        for q, estimate in predicted.items()
                        if q[0] == mask
                    ]
                )
            )
    choice = {}
    for mask, rows in errors.items():
        mae = _averages(rows)
        choice[str(mask)] = {
            "factors": _names(axes, mask),
            "mae": mae,
            "index": min(range(3), key=mae.__getitem__),
        }
    predictions = []
    for t in targets:
        estimates = _estimate(left, states, t)
        predictions.append([[*q, *v] for q, v in estimates.items()])
    return {
        "version": FORMAT,
        "hardware": hardware,
        "design": design,
        "axes": list(axes),
        "methods": list(MODELS),
        "preference": choice,
        "training": sha(encode([asdict(p) for p in training])),
        "targets": sha(encode([asdict(p) for p in targets])),
        "forecast": predictions,
        "activation_allowed": False,
    }


def prepare(study):
    require(type(study) is Study)
    targets = tuple(Target(p.task, p.controls) for p in study.validation)
    return freeze(study.hardware, study.design, study.training, targets)


def _summaries(rows):
    by_task = {}
    for sample, group, order, lo, mid, hi in rows:
        by_task.setdefault((sample, group, order), []).append((lo, mid, hi))
    by_group = {}
    for (_, g, d), task in by_task.items():
        by_group.setdefault((g, d), []).append(
            tuple(median(x[j] for x in task) for j in range(3))
        )
    results = []
    for d, tag in enumerate(ORDERS):
        values = [
            tuple(median(x[j] for x in items) for j in range(3))
            for (_, v), items in by_group.items()
            if v == d
        ]
        require(values and all(a <= b <= c for a, b, c in values))
        results.append(
            {
                "order": tag,
                "groups": len(values),
                "median": float(median(v[1] for v in values)),
                "smallest_group_lower": float(min(v[0] for v in values)),
                "largest_group_upper": float(max(v[2] for v in values)),
                "positive_groups": sum(v[0] > 0 for v in values),
                "negative_groups": sum(v[2] < 0 for v in values),
            }
        )
    return results


def _quality(errors):
    """Compute equal task weight, including when shapes have unequal depth."""

    def measure(chosen):
        tasks = {}
        for sample, _, _, _, err in chosen:
            tasks.setdefault(sample, []).append(err)
        mae = _averages([_averages(t) for t in tasks.values()])
        return {"tasks": len(tasks), "mae": mae, "better": mae[2] < min(mae[:2])}

    overall = measure(errors)
    shapes = [
        measure([r for r in errors if r[2] == s])
        for s in sorted({r[2] for r in errors})
    ]
    orders = [measure([r for r in errors if r[3] == d]) for d in range(2)]
    omitted = [
        measure([r for r in errors if r[1] != g])
        for g in sorted({r[1] for r in errors})
    ]
    cells = [
        measure([r for r in errors if r[2] == s and r[3] == d])
        for s in sorted({r[2] for r in errors})
        for d in range(2)
    ]
    return {
        "overall": overall,
        "per_shape": shapes,
        "per_order": orders,
        "per_shape_and_order": cells,
        "drop_one_group": omitted,
        "stable_advantage": all(
            v["better"] for v in (overall, *shapes, *orders, *omitted, *cells)
        ),
    }


def _phase(panels, plan):
    rows = {m: [] for m in range(1, 8)}
    changes = {m: [0, 0, 0, 0] for m in (1, 2, 4)}
    errors = {m: [] for m in rows}
    trace = []
    for i, p in enumerate(panels):
        targets = _effects(p)
        if plan is not None:
            predictions = {tuple(v[:4]): v[4:] for v in plan["forecast"][i]}
            require(set(predictions) == set(targets))
        for key, (a, b, c, flip) in targets.items():
            mask, base, ref, d = key
            sample, group = p.task.sample, p.task.group
            rows[mask].append((sample, group, d, a, b, c))
            if flip and ref == d == 0:
                # A veto belongs to the whole response. Count each edge once.
                changes[mask][2 * flip[0] + flip[1]] += 1
            if plan is not None:
                v = predictions[key]
                idx = plan["preference"][str(mask)]["index"]
                errors[mask].append(
                    (
                        sample,
                        group,
                        p.controls,
                        d,
                        tuple(abs(float(b) - x) for x in (v[0], v[1], v[idx])),
                    )
                )
            trace.append(
                [sample, mask, base, ref, d, float(a), float(b), float(c), flip]
            )
    reports = {}
    for m, values in rows.items():
        details = {"contrasts": len(values), "groups_by_order": _summaries(values)}
        if m in changes:
            require(sum(changes[m]) == 4 * len(panels))
            details["response_transitions"] = dict(
                zip(
                    ("both_vetoed", "veto_to_pass", "pass_to_veto", "both_passed"),
                    changes[m],
                    strict=True,
                )
            )
        if plan is not None:
            details["errors"] = _quality(errors[m])
        reports[str(m)] = details
    return reports, trace


def evaluate(study, plan, expected):
    """Replay the complete held-out set using an externally committed plan."""
    require(digest(expected) and type(plan) is dict and sha(encode(plan)) == expected)
    require(encode(prepare(study)) == encode(plan))
    left, a = _phase(study.training, None)
    right, b = _phase(study.validation, plan)
    effects = {}
    for name, pref in plan["preference"].items():
        groups = left[name]["groups_by_order"] + right[name]["groups_by_order"]
        sign = "unresolved"
        if all(r["positive_groups"] == r["groups"] for r in groups):
            sign = "repeated_positive_groups"
        elif all(r["negative_groups"] == r["groups"] for r in groups):
            sign = "repeated_negative_groups"
        effects[name] = {
            "factors": pref["factors"],
            "classification": sign,
            "forecaster": MODELS[pref["index"]],
            "training_mae": pref["mae"],
            "training": left[name],
            "validation": right[name],
        }
    panels = study.training + study.validation
    traces = {"training": a, "validation": b}
    return {
        "version": FORMAT,
        "scope": "isolated_cpu_factorial",
        "plan": expected,
        "study": sha(study.dump()),
        "model": study.model,
        "hardware": study.hardware,
        "parent": study.parent,
        "training_methods": list(MODELS),
        "validation_methods": ["zero", "median", "selected"],
        "effects": effects,
        "changes": len(a) + len(b),
        "trace": sha(encode(traces)),
        "responses": 8 * len(panels),
        "measurement_ns": sum(r.cost for p in panels for r in p.responses),
        "causal_mechanism_established": False,
        "hardware_transfer": False,
        "activation_allowed": False,
        "g2": False,
        "production_updates": 0,
    }, traces
