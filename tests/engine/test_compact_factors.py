"""Reference algebra, blindness and schema preservation of CPU counterexperiments."""

from itertools import product

import pytest

from ironmule import trial_ablation as old
from ironmule import trial_factorial as new
from ironmule._experience_store import encode, sha
from ironmule.trial_evidence import Pair, Panel, Response, Study
from ironmule.trial_history import Conditions


def _hash(*args):
    return sha(encode(args))


def _panel(axes, *, harm=False):
    design = _hash("isolated")
    panels = []
    for group in range(6):
        task = Conditions(
            _hash("panel", group), _hash("width", group), (group / 8,), 1_000_000
        )
        responses = []
        for i, bits in enumerate(product((False, True), repeat=3), 1):
            a, b, c = bits
            cost = 200 - 10 * a - 5 * b + 3 * c - 2 * b * c - 7 * a * b * c
            late = cost + (51 if harm and group == 5 and a else 0)
            program = _hash(design, i, dict(zip(axes, bits, strict=True)))
            pairs = (
                Pair(_hash("layer"), (200, cost, 200, late, 200, 200), (300,) * 6),
            )
            responses.append(Response(program, _hash(i, group, late), pairs))
        panels.append(Panel(task, tuple(responses)))
    return Study(
        _hash("cpu"),
        design,
        _hash("model"),
        _hash("parent"),
        _hash("proof"),
        tuple(panels[:4]),
        tuple(panels[4:]),
    )


def test_independent_effects_preserve_cost_and_reject_a_single_adverse_order():
    normal = _panel(new.AXES)
    bad = _panel(new.AXES, harm=True)
    plan = new.prepare(normal)
    assert plan == new.prepare(bad)
    assert plan["preference"]["4"]["index"] == 1
    assert plan["preference"]["4"]["checked_slices"] == 10
    pin = sha(encode(plan))
    summary, _ = new.evaluate(normal, plan, pin)
    harmed, _ = new.evaluate(bad, plan, pin)
    assert summary["changes"] == 38 * 6
    assert summary["measurement_ns"] == 6 * 8 * 300 * 6
    assert summary["effects"]["7"]["factors"] == list(new.AXES)
    assert summary["effects"]["4"]["classification"] == "repeated_positive_groups"
    assert summary["effects"]["1"]["classification"] == "repeated_negative_groups"
    assert harmed["effects"]["4"]["classification"] == "unresolved"
    assert not any(
        summary[k]
        for k in (
            "activation_allowed",
            "g2",
            "causal_mechanism_established",
            "hardware_transfer",
        )
    )
    plan["preference"]["4"]["index"] = 0
    with pytest.raises(ValueError):
        new.evaluate(bad, plan, sha(encode(plan)))


def test_wrong_program_identity_or_missing_control_is_never_reinterpreted_as_compact():
    with pytest.raises(ValueError):
        new.prepare(_panel(tuple(reversed(new.AXES))))
    data = _panel(new.AXES)
    unknown = tuple(
        new.Target(item.task, (_hash("other"),)) for item in data.validation
    )
    with pytest.raises(ValueError):
        new.freeze(data.hardware, data.design, data.training, unknown)
    with pytest.raises(ValueError):
        new.freeze(data.hardware, data.design, data.training, data.validation)


@pytest.mark.parametrize("axes", old.AXES)
def test_all_earlier_schemas_keep_their_exact_results(axes):
    data = _panel(axes, harm=True)
    before = old.prepare(data)
    after = new.prepare(data)
    assert encode(before) == encode(after)
    pin = sha(encode(before))
    assert encode(old.evaluate(data, before, pin)) == encode(
        new.evaluate(data, after, pin)
    )
