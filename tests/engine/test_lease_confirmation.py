"""Reproduce the exact confirmation blind spot with no provider or authority."""

from dataclasses import replace
from itertools import product

from lab.portable_gpu import lease_confirmation as c


def panel(series):
    return tuple(
        c.Sample(
            (3 * i + 1) * c.SECOND,
            (3 * i + 1) * c.SECOND,
            (3 * i + 2) * c.SECOND,
            (3 * i + 1) * c.SECOND,
            True,
            True,
            True,
            701000 * x,
        )
        for i, x in enumerate(series)
    )


def test_only_one_complete_transition_is_compatible_with_five_pending_reads():
    rows = c.compatible()
    assert len(rows) == 16
    assert [r for r in rows if r[1] and r[2]] == [[5, True, True, True]]
    for i, rest, graph, positive in rows:
        prior = list(panel([0] * 6))
        prior[i] = replace(
            prior[i], listed=rest, metered=graph, micros_per_hour=701000 * positive
        )
        if not rest or not graph:
            assert c.read_step(tuple(prior), 690000) is c.Step.FAIL


def test_no_window_boundary_confers_a_pair_or_releases_the_time_bounds():
    for zeros in range(19):
        prefix = panel([0] * zeros + [1] * 3)
        seen = False
        for n in range(1, min(19, len(prefix) + 1)):
            decision = c.read_step(prefix[:n], 690000)
            if n == zeros + 2 + int(zeros % 6 == 5):
                assert decision is c.Step.PAIR
                if n < len(prefix):
                    assert c.read_step(prefix[: n + 1], 690000) is c.Step.FAIL
                seen = True
                break
            if n == 18:
                assert decision is c.Step.FAIL
            elif n % 6 == 0:
                assert decision is c.Step.BOUNDARY
            else:
                assert decision is c.Step.MORE
        assert seen == (zeros <= 16)


def test_partial_empty_disputed_or_stale_observation_can_never_be_recovered_by_truncation():
    ok = panel([0] * 5 + [1] * 3)
    assert c.read_step(ok, 690000) is c.Step.PAIR
    for i, field in product(range(8), ("bound", "listed", "metered")):
        bad = list(ok)
        bad[i] = replace(bad[i], **{field: False})
        assert c.read_step(tuple(bad), 690000) is c.Step.FAIL
    for edit in (
        {"micros_per_hour": 0},
        {"micros_per_hour": 689999},
        {"micros_per_hour": 702000},
        {"micros_per_hour": 740001},
        {"micros_per_hour": True},
        {"wall_ns": 0},
        {"elapsed_ns": 0},
        {"booking_age_ns": 110 * c.SECOND},
        {"submitted_age_ns": 120 * c.SECOND},
    ):
        assert c.read_step((*ok[:-1], replace(ok[-1], **edit)), 690000) is c.Step.FAIL
    assert c.read_step(ok, 700001) is c.Step.FAIL
    assert c.read_step(ok, True) is c.Step.FAIL
    for start in (35, 105):
        v = start * c.SECOND
        assert (
            c.read_step(
                (
                    replace(
                        ok[0],
                        elapsed_ns=v,
                        wall_ns=v,
                        booking_age_ns=v,
                        submitted_age_ns=v,
                    ),
                ),
                690000,
            )
            is c.Step.FAIL
        )
