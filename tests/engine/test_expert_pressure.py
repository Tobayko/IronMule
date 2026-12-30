"""The offline issue forecast must abstain on aliasing, leakage and drift."""

import zlib

import pytest

from ironmule import expert_pressure as model
from lab.portable_gpu import dream_pairs494_counters as trace

IMAGE = "e" * 64


def panel():
    result = []
    for i, (empty, single, nine, full) in enumerate(
        [
            (4, 1, 1, 1),
            (3, 3, 2, 1),
            (4, 1, 1, 2),
            (4, 2, 1, 1),
            (5, 3, 3, 3),
            (7, 1, 2, 5),
            (9, 3, 1, 1),
            (11, 4, 0, 9),
            (3, 0, 0, 1),
            (0, 1, 1, 0),
        ]
    ):
        widths = {
            str(k): v for k, v in [(0, empty), (4, single), (9, nine), (16, full)] if v
        }
        pairs = nine + full
        result.append(
            {
                "id": str(i),
                "widths": widths,
                "metadata": -3 * empty - single - 2 * pairs,
                "input": -93 * pairs + 4 * (9 * nine + 16 * full),
                "issued": 7 * single + 11 * pairs - 3 * nine,
                "enabled": 5 * single + 9 * pairs - 3 * nine,
            }
        )
    return result


def test_identify_an_edge_without_granting_rights_to_another_image():
    rows = panel()
    # With one other paired width the two boundary explanations are
    # aliased. The model must wait until a third width disambiguates it.
    assert not model.calibrate(rows, image=IMAGE, split=7)["usable_offline"]
    release(rows)
    guess = model.calibrate(rows, image=IMAGE, split=7)
    assert (
        guess["usable_offline"]
        and not guess["adopt"]
        and guess["device_prediction"] is None
    )
    assert guess["models"]["issued"] == {"single": 7, "paired": 11, "pair_9": -3}
    assert model.estimate({"7": 2, "11": 2, "9": 1}, guess, image=IMAGE) == {
        "metadata": -8,
        "input": -93 * 3 + 4 * 31,
        "issued": 44,
        "enabled": 34,
    }
    with pytest.raises(ValueError):
        model.estimate({"9": 1}, guess, image="0" * 64)


def release(rows):
    # Replacing a full pair changes input, not its fixed work or header cost.
    row = rows[0]
    row["widths"]["13"] = row["widths"].pop("16")
    row["input"] -= 12


def test_late_regression_vetoes_use_and_never_retrains_on_the_failed_fold():
    rows = panel()
    release(rows)
    baseline = model.calibrate(rows, image=IMAGE, split=7)
    rows[-1]["enabled"] -= 1
    miss = model.calibrate(rows, image=IMAGE, split=7)
    assert miss["models"] == baseline["models"] and not miss["usable_offline"]
    assert miss["validation"]["enabled"]["fit"] == {
        "size": 3,
        "misses": 1,
        "absolute": 1,
        "largest": 1,
    }
    with pytest.raises(ValueError):
        model.estimate(rows[0]["widths"], miss, image=IMAGE)
    rows[-1] = rows[0]
    with pytest.raises(ValueError):
        model.calibrate(rows, image=IMAGE, split=7)


def test_refuse_noncanonical_or_impossible_counts_and_unidentified_effects():
    for obj in (
        {},
        {"00": 1},
        {"0": False},
        {"17": 1},
        {"2": 0},
        {"10": 257},
        {"4": 1, "9": 256},
    ):
        with pytest.raises(ValueError):
            model.features(obj)
    obs = [{"id": str(i), "value": i, "widths": {"1": i, "9": i}} for i in range(1, 8)]
    assert model.fit(obs, target="work") is None


def test_refuse_missing_counters_concatenated_streams_and_false_shapes():
    stream = zlib.compress(b"t" * 24)
    assert trace.unpack(stream, 24) == b"t" * 24
    for b in (
        stream + stream,
        stream[:-1],
        zlib.compress(b"t" * 25),
        stream + b"x",
        b"",
    ):
        with pytest.raises(ValueError):
            trace.unpack(b, 24)
    sample = {
        "header": IMAGE,
        "n": 110,
        "graph": 0,
        "layer": 2,
        "width": 9,
        "mode": "pair",
    }
    assert trace.shape(sample) == trace.Shape(9, False)
    for change in (
        {"layer": 3},
        {"width": True},
        {"n": 108},
        {"mode": "single"},
        {"mode": "legacy"},
        {"header": "0" * 63},
    ):
        with pytest.raises(ValueError):
            trace.shape(sample | change)
