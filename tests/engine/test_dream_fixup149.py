"""Can empty lanes be confused with empty launches or with faster service?"""

from collections import Counter

import pytest

from lab.portable_gpu import dream_consumer150 as native
from lab.portable_gpu import dream_fixup149 as f
from lab.portable_gpu import dream_fixup151 as check
from lab.portable_gpu import dream_fixup152_memory as memory


def test_fallback_lanes_do_not_imply_a_redundant_launch():
    assert f.config(110, 2048, 32) == (128, 1, 8)
    r = f.ownership(110, 2048, 32, 128, 8)
    assert r["routes"] == [[7, 0, [6, 5, 4, 3, 2, 1, 0]]]
    assert (r["ctas"], r["reducing"], r["writing"]) == (32, 4, 1)
    assert r["written_elements"] == 32 * 110
    assert r["contributing_elements"] == 7 * 32 * 110
    assert r["read_elements"] == 7 * 128 * 128


def test_missing_work_and_partial_boundaries_are_distinct():
    for g in (1, 7):
        assert f.ownership(13, 256, 32, 16, g)["routes"] == []
    # G > T alone does not force all tiles to be split.
    tail = f.ownership(83, 512, 4096, 96, 33)
    assert (tail["split"], tail["tiles"]) == (16, 32)
    assert f.config(110, 2048, 40 * 128) == (112, 40, 84)
    assert f.config(220, 2048, 40 * 128) == (112, 80, 80)


def test_forward_owner_matches_block_intersections_on_new_lengths():
    # Independently intersect each block with every tile. Include non-warp
    # row boundaries, empty x ranges and whole tiles assigned to one block.
    for n, k, m, j in [
        (9, 512, 1, 16),
        (79, 768, 255, 64),
        (153, 1024, 481, 128),
        (201, 1792, 640, 112),
    ]:
        for g in (2, 3, 7, 13, 31, 53, 84):
            actual = f.ownership(n, k, m, j, g)
            tiles = actual["tiles"]
            chunks = k // 256
            limits = [x * chunks * tiles // g for x in range(g + 1)]
            expected = []
            for t in range(tiles):
                blocks = [
                    x
                    for x in range(g)
                    if max(limits[x], t * chunks) < min(limits[x + 1], (t + 1) * chunks)
                ]
                if len(blocks) > 1:
                    expected.append([blocks[-1], t, blocks[-2::-1]])
            assert actual["routes"] == expected


def test_raw_source_and_unknown_architecture_cannot_enter_compiler():
    with pytest.raises(ValueError, match="foreign kernel"):
        native.exercise(b"untrusted")
    with pytest.raises(ValueError, match="unsupported"):
        f.config(110, 544, 2048)
    with pytest.raises(ValueError, match="unsupported"):
        f.ownership(110, 2048, 32, 112, 8)
    with pytest.raises(ValueError, match="GGUF prefix"):
        f.descriptors(b"partial")


def window():
    symbols = []
    expected = Counter()

    def push(dtype, j, g, kind=False, fb=False):
        suffix = "" if kind else ", false, false"
        fn = "mul_mat_q_stream_k_fixup" if kind else "mul_mat_q"
        symbols.append(
            [
                f"void {fn}<(ggml_type){dtype}, {j}, {str(fb).lower()}, (ggml_prec)30{suffix}>(",
                [g, 4 if kind else 1, 1],
                [32, 4 if kind else 8, 1],
            ]
        )

    for (k, m), count in sorted(f.cases().items()):
        j, _, g = f.config(110, k, m)
        for _ in range(count):
            symbols.append([check.CONVERTER, [110, k // 512, 1], [128, 1, 1]])
            for kind in (False, True):
                push(8, j, g, kind, m < 128)
            expected[check.key(g, j, m < 128, k // 512)] += 1
    for _ in range(39):
        push(12, 112, 84)
        push(13, 112, 84)
    events = [[i, 1, i] for i in range(len(symbols))]
    batch = {
        "prompt": 110,
        "decode": 0,
        "logits": 2,
        "span_ns": len(events),
        "events": events,
    }
    prev = {"prompt": 110, "ns": {"q8": 307, "fix8": 307, "other": len(events) - 614}}
    return batch, symbols, prev, expected


def test_converter_splits_ambiguous_grid_but_not_ambiguous_rows():
    b, s, p, t = window()
    row = check.triples(b, s, p, t)
    assert row["times"]["32/112/0/1"]["calls"] == 39
    assert row["times"]["32/112/0/4"]["calls"] == 98
    assert row["times"]["84/112/0/4"]["calls"] == 70
    # Same producer + consumer grid and same timing, wrong conversion.
    s[0][1][1] = 4
    with pytest.raises(ValueError, match="census"):
        check.triples(b, s, p, t)


def test_equal_total_time_cannot_hide_overlap_fusion_or_wrong_partner():
    for defect, error in (
        ("fusion", "fusion"),
        ("overlap", "exclusive"),
        ("swap", "unmatched"),
        ("time", "reconciliation"),
    ):
        b, s, p, t = window()
        if defect == "fusion":
            s[1][0] = s[1][0].replace("30, false", "30, true")
        elif defect == "overlap":
            b["events"][1][0] = 0
        elif defect == "swap":
            s[2][1][0] = 8
        else:
            p["ns"].update(q8=308, fix8=306)
        with pytest.raises(ValueError, match=error):
            check.triples(b, s, p, t)


def test_prediction_never_calibrates_on_the_target_or_its_seed():
    rows = [
        {
            "width": n,
            "label": str(seed) + "-trial",
            "times": {"g": {"calls": 1, "fix_ns": int(seed) if n == 26 else 99}},
        }
        for seed in f.cost.prior.SEEDS
        for n in [26] * 32 + [110] * 6
    ]
    geom = {
        "by_width": {
            str(n): {"work": {"read_elements": r}} for n, r in ((26, 2), (110, 8))
        }
    }
    scores = check.proportionality(rows, geom)
    for result in scores.values():
        train = int(result["calibration_seed"])
        assert result["costs"]["calls"]["prediction_ns"] == 6 * train
        assert result["costs"]["read_elements"]["prediction_ns"] == 24 * train
        assert result["costs"]["read_elements"]["disjoint"]
    with pytest.raises(ValueError, match="coverage"):
        check.proportionality(rows[:-1], geom)


def test_advisory_fails_before_journal_write_on_missing_or_stale_inputs():
    with pytest.raises(ValueError, match="unbound"):
        memory.reconcile({})
    with pytest.raises(ValueError, match="foreign"):
        memory.next_probe(None, None, memory.INPUTS, "old")
    with pytest.raises(ValueError, match="consumer"):
        check.replay(b"")
