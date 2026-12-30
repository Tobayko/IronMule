"""An empty differential packet must not hide a changed row or an omitted tail."""

import pytest

from ironmule.expert_dispatch_delta import Bound, Replay


def test_preserve_full_or_differential_work_for_all_legal_capacities():
    widths = tuple(range(17)) * 26
    for a in range(1, 5):
        for b in range(1, 5):
            for include in (True, False):
                policy = Replay(Bound(4, a), Bound(4, b), include)
                batches = policy.partition(widths)
                audit = policy.verify(widths, batches)
                assert audit["changed"] == abs(a - b) * 26
                assert audit["submitted"] == (
                    len(widths) if include else abs(a - b) * 26
                )
                assert audit["submitted_ctas"] + audit["retained_ctas"] == 26 * (
                    9 * 8 + 8 * 16
                )
                assert audit["submitted_words"] + audit["retained_words"] == 1024 * sum(
                    widths
                )
                assert audit["changed_words"] == 1024 * 26 * sum(
                    range(min(a, b) + 1, max(a, b) + 1)
                )


def test_unaffected_layers_are_explicit_and_partial_or_reordered_jobs_rejected():
    method = Replay(Bound(4, 2), Bound(4, 4), False)
    widths = (0, 8, 2, 9, 16, 5)
    assert method.partition(widths) == () and method.verify(widths, ())["retained"] == 6
    widths += (3, 4) * 10
    a, b = method.partition(widths)
    for wrong in (
        (),
        (a,),
        (b, a),
        (a, a),
        (b,),
        (a, b, b),
        (("single", a[1]), b),
        (("fold", a[1][:-1]), ("fold", (a[1][-1],) + b[1])),
        (a, ("fold", tuple(reversed(b[1])))),
        (a, ("fold", b[1][:-1] + (True,))),
        (a, ("fold", b[1][:-1] + (1,))),
    ):
        with pytest.raises(ValueError):
            method.verify(widths, wrong)
    with pytest.raises(ValueError):
        method.verify(widths + (17,), (a, b))
    with pytest.raises(ValueError):
        Replay(Bound(2, 2), Bound(4, 4), False)
