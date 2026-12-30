"""Check which A6000 marker intervals can be counted uniquely."""

import pytest

from lab.portable_gpu import dream_carry109_gpu as reader


def sample():
    symbols = [
        [name + "...)", list(shape), [32, 8, 1]]
        for name, shape in reader.SPECIALIZATIONS.values()
    ]
    events = [[i * 10, 8, 0] for i in range(39)] + [
        [i * 10 + 5, 4, 1] for i in range(39)
    ]
    return {
        "span_ns": 400,
        "prompt": 110,
        "logits": 2,
        "decode": 0,
        "events": sorted(events),
    }, symbols


def test_matrix_sweep_does_not_give_both_kernels_the_shared_interval():
    batch, syms = sample()
    clocks = reader.marker(batch, syms)
    assert clocks == {
        "span_ns": 400,
        "q4_ns": 195,
        "q5_ns": 39,
        "cross_family_ns": 117,
        "uncovered_ns": 49,
    }


@pytest.mark.parametrize("damage", ["missing", "grid", "template", "mixed"])
def test_shape_and_count_required_even_when_category_matches(damage):
    batch, syms = sample()
    if damage == "missing":
        batch["events"].pop()
    elif damage == "grid":
        syms[0][1][0] += 1
    elif damage == "template":
        syms[1][0] = syms[1][0].replace("13, 8", "13, 9")
    else:
        batch["decode"] = 1
    with pytest.raises(ValueError):
        reader.marker(batch, syms)
