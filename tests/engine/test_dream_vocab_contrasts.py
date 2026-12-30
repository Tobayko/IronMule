"""Known synthetic effects to check ordering, interactions and control drift."""

from copy import deepcopy
from itertools import product

import pytest

from lab.portable_gpu import dream_vocab_contrasts as analysis


def prices(i, price):
    n = len(analysis.audit.sizes(i))
    result = []
    for arm, ref in product(range(1, 9), analysis.audit.controls(i)):
        t = price(arm - 1)
        result.append(
            {
                "case": i,
                "outputs": n,
                "control": ref,
                "arm": arm,
                "directions": [
                    {
                        "elapsed": [100, t, 100],
                        "cpu": [200, 2 * t, 200],
                        "charge": [140, t + 40, 140],
                    }
                    for _ in range(2)
                ],
            }
        )
    return result


def test_repeated_switch_with_known_scale_and_work_sign():
    def cost(i):
        return 95 - 8 * bool(i & 4) - 3 * bool(i & 1)

    first, second = (
        [v for j in range(begin, begin + 16) for v in prices(j, cost)]
        for begin in (0, 16)
    )
    result, panels = analysis.compare(first, second)
    assert result["contrasts"] == 644 and result["switches"] == 1104
    for family in result["families"].values():
        n = family["summary"]
        assert n["nibble"]["typical"] == pytest.approx(0.08)
        assert n["quad_byte"]["typical"] == pytest.approx(0.03)
        assert n["nibble"]["all_switches"] == 1 and not n["nibble"]["reversal_panels"]
        assert n["broadcast"]["uniform_direction"] == 0
        assert n["nibble_and_quad_byte"]["typical"] == 0
    assert panels[0]["contrasts"]["nibble"]["changes"][0]["thread_ns"] == 16
    assert len(result["families"]["two"]["summary"]["nibble"]["widths"]) == 1
    assert not result["independent_hardware"] and not result["adopt"]


def test_conflicting_controls_do_not_support_a_persistent_effect():
    rows = prices(0, lambda i: 92 - 4 * bool(i & 1))
    stable = analysis.panel(0, rows)
    assert stable["contrasts"]["quad_byte"]["direction"] == 1
    changed = deepcopy(rows)
    for row in changed:
        if row["control"] == -1 and row["arm"] % 2:
            row["directions"][1]["elapsed"][2] = 111
    checked = analysis.panel(0, changed)["contrasts"]["quad_byte"]
    assert (
        checked["median"] > 0
        and checked["direction"] == 0
        and checked["control_sensitive"] == 1
    )
    changed[0] = changed[1]
    with pytest.raises(ValueError):
        analysis.panel(0, changed)


def test_interaction_reverses_sign_without_permitting_a_main_effect_claim():
    rows = prices(18, lambda i: 80 if bool(i & 4) == bool(i & 1) else 100)
    contrasts = analysis.panel(18, rows)["contrasts"]
    assert contrasts["nibble_and_quad_byte"]["median"] == pytest.approx(0.20)
    assert contrasts["quad_byte"]["median"] == contrasts["nibble"]["median"] == 0
    assert contrasts["quad_byte"]["reversal"] and contrasts["nibble"]["reversal"]
    assert not contrasts["quad_byte"]["every_flip"]
