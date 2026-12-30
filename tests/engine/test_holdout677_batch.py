"""Cross the former 2,678-call limit without accepting a charge from the old study."""

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_holdout677_batch as batch


def test_count_input_extent_and_inactive_grid_at_all_widths():
    for width in range(17):
        kind = "fold" if 0 < width <= 4 else "pair" if width > 8 else "single"
        blocks = 16 if width > 8 else 8
        side = {"single": 17196, "fold": 13500, "pair": 17292}[kind]
        for n in (1, 7, 12):
            assert batch.size(kind, [width] * n) == {
                "ctas": blocks * n,
                "words": 1024 * n * width,
                "size": 8 + n * (92 + (1179648 if width else 0) + 2304 * width),
                "bytes": n * (4096 * width + blocks * side),
            }
        for name in set(batch.IMAGES) - {kind}:
            with pytest.raises(ValueError):
                batch.size(name, [width])
    assert batch.size("single", [0, 5, 8]) == {
        "ctas": 24,
        "words": 13312,
        "size": 2389532,
        "bytes": 465952,
    }
    for x in ([], [False], [4.0], [17], [-1], [0] * 13):
        with pytest.raises(ValueError):
            batch.size("single", x)


def test_reject_foreign_ticket_and_moved_accounting_before_runtime():
    plan = dict(
        scope=batch.STUDY,
        index=110,
        ordinal=3008,
        kind="fold",
        widths=[1, 2, 3, 4],
        ctas=32,
        words=10240,
        size=4742008,
        bytes=472960,
        **{k: sha(k.encode()) for k in batch.HASHES},
    )
    batch.validate(plan)
    with pytest.raises(ValueError):
        batch.core.sizes(plan)
    for field in batch.STATS:
        for alt in (plan[field] - 1, plan[field] + 1, float(plan[field])):
            with pytest.raises(ValueError):
                batch.validate(plan | {field: alt})
    for field in batch.HASHES:
        with pytest.raises(ValueError):
            batch.validate(plan | {field: "x" * 64})
    for update in (
        {"scope": batch.core.corpus.PRIMARY},
        {"kind": "single"},
        {"index": 111},
        {"ordinal": 3009},
        {"index": True},
        {"ordinal": False},
        {"labels": []},
        {"widths": [1, 2, 3, 5]},
    ):
        with pytest.raises(ValueError):
            batch.validate(plan | update)
