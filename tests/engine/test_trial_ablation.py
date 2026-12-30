"""Factor orientation, no leakage, veto counts, instability and damaged plans."""

from dataclasses import replace
from fractions import Fraction
from itertools import product

import pytest

from ironmule import trial_ablation as model
from ironmule._experience_store import encode, sha
from ironmule.trial_evidence import Pair, Panel, Response, Study
from ironmule.trial_history import Conditions


def _hash(*x):
    return sha(encode(x))


def _study(*, adverse=False, noisy=False):
    panels = []
    design = _hash("test")
    for group in range(6):
        label = _hash("sample", group)
        task = Conditions(label, _hash("group", group), (group / 8,), 10_000)
        responses = []
        for i, bits in enumerate(product((False, True), repeat=3), 1):
            a, b, c = bits
            op = _hash(design, i, dict(zip(model.AXES[1], bits, strict=True)))
            cost = 100 - 4 * a - 7 * b - 9 * c - 3 * b * c - 2 * a * b * c
            y = cost + 30 * c if group == 5 and adverse else cost
            other = 175 if noisy else 100
            p = Pair(_hash("control"), (100, cost, other, y, 100, other), (200,) * 6)
            responses.append(
                Response(op, _hash("receipt", group, i, cost, y, other), (p,))
            )
        panels.append(Panel(task, tuple(responses)))
    return Study(
        _hash("CPU"),
        design,
        _hash("model"),
        _hash("G1"),
        _hash("rules"),
        tuple(panels[:4]),
        tuple(panels[4:]),
    )


def _report(s):
    fixed = model.prepare(s)
    return model.evaluate(s, fixed, sha(encode(fixed)))


def test_all_interactions_match_analytic_differences_in_both_orders():
    s = _study()
    changes = model._effects(s.training[0])
    expected = [None, 9, 7, 3, 4, 0, 0, 2]
    for mask, d in product(range(1, 8), range(2)):
        x = Fraction(expected[mask], 100)
        assert changes[mask, 0, 0, d][:3] == (x, x, x)
    assert changes[3, 4, 0, 0][1] == Fraction(5, 100)
    report, trace = _report(s)
    assert report["changes"] == 38 * 6 == sum(map(len, trace.values()))
    assert report["measurement_ns"] == 6 * 8 * 6 * 200
    pull = report["effects"]["1"]
    assert (
        pull["factors"] == ["pull"]
        and pull["classification"] == "repeated_positive_groups"
    )
    assert pull["forecaster"] == "median"
    # Comparisons per edge use the same responses twice, accounting uses one label only.
    counts = pull["training"]["response_transitions"]
    assert sum(counts.values()) == 16 and counts["veto_to_pass"] == 4
    assert pull["validation"]["errors"]["overall"]["mae"][2] == 0
    assert not pull["validation"]["errors"]["stable_advantage"]
    assert not any(
        report[k]
        for k in (
            "activation_allowed",
            "hardware_transfer",
            "causal_mechanism_established",
            "g2",
        )
    )


def test_forecast_does_not_read_validation_and_both_orders_or_control_spread_can_refute_it():
    good, bad, wide = _study(), _study(adverse=True), _study(noisy=True)
    assert model.prepare(good) == model.prepare(bad)
    for s in (bad, wide):
        report, _ = _report(s)
        assert report["effects"]["1"]["classification"] == "unresolved"
    assert (
        _report(bad)[0]["effects"]["1"]["validation"]["response_transitions"][
            "pass_to_veto"
        ]
        > 0
    )
    plan = model.prepare(good)
    plan["forecast"][-1][-1][-1] += 0.01
    with pytest.raises(ValueError):
        model.evaluate(good, plan, sha(encode(plan)))


def test_unidentified_layout_alias_or_stale_task_is_refused():
    s = _study()
    with pytest.raises(ValueError):
        model.prepare(replace(s, design=_hash("foreign")))
    with pytest.raises(ValueError):
        model.identify(s.design, s.training[0].programs[::-1])
    with pytest.raises(ValueError):
        model.prepare(replace(s, training=s.training[:-1]))

    targets = tuple(model.Target(p.task, p.controls) for p in s.validation)
    with pytest.raises(ValueError):
        model.freeze(
            s.hardware,
            s.design,
            s.training,
            (model.Target(s.training[0].task, s.training[0].controls), targets[1]),
        )
    with pytest.raises(ValueError):
        model.freeze(
            s.hardware,
            s.design,
            s.training,
            (replace(targets[0], references=(_hash("unknown"),)), targets[1]),
        )
    plan = model.prepare(s)
    with pytest.raises(ValueError):
        model.evaluate(replace(s, hardware=_hash("cpu2")), plan, sha(encode(plan)))
