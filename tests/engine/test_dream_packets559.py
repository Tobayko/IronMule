"""An address effect needs both matched arms and all four corners."""

import pytest

from lab.portable_gpu import dream_packets559_effect as check


def test_second_header_and_row_effect_are_separated():
    variants = [
        [h, m]
        for h in (False, True)
        for m in (15, 0, 1, 2, 4, 8)
        if h or m not in (15, 0)
    ]
    plan = {
        "arms": ["k"],
        "prior": [[False, 15], [False, 0]],
        "variants": variants,
        "threshold": 5,
    }
    records, details, old, rows = {}, {}, {}, {}
    for use, slot, book in (
        (True, ("0", "2"), plan["prior"]),
        (False, range(10), variants),
    ):
        for i, (h, m) in zip(slot, book, strict=True):
            tag = str(i) + "k"
            recovered = m == 2 or m == 15
            gap = 12 + int(h) + 16 * recovered + int(h and m == 2) * 3
            steps = [
                {"header": 3, "commit": 8, "wait": 38, "delta": 35},
                {"header": 47, "commit": 51, "wait": 47 + gap, "delta": gap},
            ]
            (old if use else records)[tag] = {
                "metrics": {"single_lead": gap, "single_sites": 690 - 8 * (m != 15)}
            }
            (rows if use else details)[tag] = {"schedule": {"single": {"steps": steps}}}
    effects, forecast = check.interactions(plan, records, details, old, rows)
    assert effects["k"]["2"]["interaction"]["second"] == 3
    assert forecast["ablation"] and forecast["header"] and forecast["plain_works"] == 1
    details["1k"]["schedule"]["single"]["steps"][0]["header"] += 1
    with pytest.raises(ValueError):
        check.interactions(plan, records, details, old, rows)
