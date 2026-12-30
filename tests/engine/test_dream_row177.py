"""Probe the boundary between synthetic CPU identities and device claims."""

import pytest

from lab.portable_gpu import dream_row179 as study

trace = study.trace
plan = study.plan


def fixture():
    rows = tuple((j // 55, j % 55, int(j % 55 == 54)) for j in range(110))
    return plan.Segment(
        0, "fixture", 0, rows, tuple((2 + 45 * j) % 512 for j in range(110))
    )


def test_router_alias_in_first_rank_cannot_hide_a_row_exchange():
    tags = (0, 256, 255, 511)
    body = trace.oracle(tags)
    first = [trace.SLOT.unpack_from(body, i * trace.ROW) for i in range(4)]
    assert first[0] == (0, 0, 15, 15, 15, 15, 30, 30)
    assert first[1] == (0, 0, 3855, 15, 15, 15, 3870, 30)
    assert body[trace.SLOT.size] == 1 and body[trace.ROW + trace.SLOT.size] == 3
    with pytest.raises(ValueError, match="origin"):
        trace.require_origin((256, 0, 255, 511), body)


@pytest.mark.parametrize(
    ("kind", "stage"),
    [
        (2, "activation"),
        (3, "activation"),
        (4, "down"),
        (5, "selection"),
        (6, "activation"),
    ],
)
def test_localization_with_unchanged_histograms(kind, stage):
    segment = fixture()
    tags = segment.tags
    body = trace.oracle(tags, kind)
    actual, bad = trace.diagnosis(tags, body)
    assert actual == stage and bad["output"] > 0
    assert (bad["agreement"] > 0) == (kind == 4)
    movement = trace.order(110, kind)
    with pytest.raises(ValueError, match="origin"):
        trace.require_origin(tags, body)
    if kind in (4, 5):
        with pytest.raises(ValueError, match="origin"):
            study.project(segment, body, movement)
    else:
        assert study.recover(tags, body, movement) == trace.oracle(tags)
        result = study.project(segment, body, movement)
        assert result["wrong_owners"] == {2: 0, 3: 2, 6: 54}[kind]


def test_down_only_fault_is_invisible_to_up_and_gate_payload():
    tags = fixture().tags
    base, changed = (
        list(trace.SLOT.iter_unpack(trace.oracle(tags, k))) for k in (0, 4)
    )
    assert all(
        a[0] == b[0] and a[2:7] == b[2:7] for a, b in zip(base, changed, strict=True)
    )
    assert sum(a[-1] != b[-1] for a, b in zip(base, changed, strict=True)) == 16
    damaged = bytearray(trace.oracle(tags, 4))
    damaged[-1] ^= 1
    with pytest.raises(ValueError, match="inconsistent projections"):
        trace.diagnosis(tags, bytes(damaged))


def test_duplicate_partial_and_inverted_permutations_fail():
    tags = fixture().tags
    body = trace.oracle(tags, 6)
    good = trace.order(110, 6)
    for order in (
        good[:-1],
        (False, *good[1:]),
        (1, *good[1:]),
        tuple(good.index(i) for i in range(110)),
    ):
        with pytest.raises(ValueError):
            study.recover(tags, body, order)
    with pytest.raises(ValueError, match="invalid origin"):
        trace.require_origin(tags[:-1] + tags[:1], body)


def test_output_selection_requires_the_same_original_row_bytes():
    group = plan.Segment(
        3, "other", 1, ((1, 0, 0), (1, 1, 1), (2, 0, 0), (2, 1, 1)), (2, 7, 9, 13)
    )
    plain = trace.HEADER.pack(3, 0, 4) + trace.oracle(group.tags)
    crop = trace.HEADER.pack(3, 1, 2) + trace.oracle((7, 13))
    data = plain + crop
    assert len(list(trace.frames([group], data, b""))) == 2
    for wrong in (
        crop + plain,
        data[:-1],
        data + b"x",
        plain + crop[:6] + trace.oracle((13, 7)),
    ):
        with pytest.raises(ValueError):
            list(trace.frames([group], wrong, b""))
    with pytest.raises(ValueError, match="unassigned"):
        list(trace.frames([group], data, b"x"))


def test_lost_control_or_replaced_intervention_rejected():
    group = fixture()

    def frame(kind):
        tags = (group.tags[54], group.tags[109]) if kind == 1 else group.tags
        return trace.HEADER.pack(0, kind, len(tags)) + trace.oracle(tags, kind)

    plain = frame(0) + frame(1)
    original = b"".join(frame(k) for k in plan.FAULTS)
    assert len(list(trace.frames([group], plain, original))) == 7
    for damaged in (
        original[:-1],
        original[:6] + trace.oracle(group.tags) + original[len(frame(2)) :],
        original[len(frame(2)) :],
    ):
        with pytest.raises(ValueError):
            list(trace.frames([group], plain, damaged))


def test_no_native_launch_on_unbound_plan_or_image(tmp_path):
    with pytest.raises(ValueError, match="unrelated applied rows"):
        plan.segments({k: b"" for k in plan.INPUTS})
    file = tmp_path / "unknown"
    file.write_bytes(b"unknown")
    with pytest.raises(ValueError, match="unbound session"):
        trace.build.execute(tmp_path, file, file, None)
    with pytest.raises(ValueError, match="unknown driver"):
        trace.build.compile_unit(file, tmp_path, tmp_path)
