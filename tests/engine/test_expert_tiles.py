"""Independently enumerate owners, rounds and charges of the J8 partition."""

from itertools import pairwise

import pytest

from ironmule import expert_tiles as plans


def counts(n, prefix, length):
    q, t = divmod(8 * n - prefix - length, n)
    values = [prefix, length, *[n] * q, t]
    return tuple(values + [0] * (256 - len(values)))


def oracle(table, n, indices, p):
    groups = {i: (i,) for i in indices}
    if p.kind == "suffix":
        active = indices[len(indices) % p.group :]
        slices = [active[i : i + p.group] for i in range(0, len(active), p.group)]
    elif p.kind in ("even", "odd"):
        parity = int(p.kind == "odd")
        slices = [
            (a, b)
            for a, b in pairwise(indices)
            if b == a + 1 and b < n and a % 2 == parity
        ]
    else:
        slices = []
    for group in slices:
        _, a, b = table[group[-1]]
        if b - a >= p.threshold:
            groups.update((x, tuple(group)) for x in group)
    return groups


def test_all_legal_lengths_and_seam_parities():
    """Compare local decisions with an offline matching on sorted owners."""
    for r in range(16):
        for size in range(257):
            table = plans.descriptors(counts(256, r, size))
            selected = sorted(
                (a, b, i) for i, (e, a, b) in enumerate(table) if e == 1 and b > a
            )
            assert [(a, b) for a, b, _ in selected] == [
                (i, min(i + 8, r + size)) for i in range(r, r + size, 8)
            ]
            expected = [i for _, _, i in selected]
            for a, b, i in selected:
                seams = [k for k in range(a, b) if k % 8 == 0]
                assert i == (seams[0] // 8 if seams else 257)
            for s in plans.CHOICES:
                correct = oracle(table, 256, expected, s)
                for i, answer in correct.items():
                    assert plans._members(table, 256, i, s) == answer
                if 257 not in expected:
                    assert not plans._members(table, 256, 257, s)


def test_last_expert_tail_and_each_destination_only_once():
    """Check all valid endpoint widths including first/last ID, rows and masks."""
    for n, r, k in [
        (2, 1, 1),
        (14, 1, 12),
        (17, 3, 17),
        (25, 1, 25),
        (110, 0, 110),
        (256, 0, 256),
    ]:
        c = counts(n, r, k)
        c = c[2:] + c[:2]
        for s in plans.CHOICES:
            a = plans.assign(c, s)
            destinations = set()
            for i, group in enumerate(a.members):
                if not group:
                    continue
                g = len(group)
                for warp in range(8):
                    tile = group[warp // (8 // g)]
                    e, l, h = a.table[tile]
                    assert e == a.table[i][0]
                    y = group.index(i) * (8 // g) + warp % (8 // g)
                    for col in range(l, h):
                        assert (col, y) not in destinations
                        destinations.add((col, y))
            assert destinations == {(col, y) for col in range(8 * n) for y in range(8)}


def test_descriptor_cost_can_reverse_a_payload_win_and_disable_the_search():
    """Keep the original single-tile path for sparse or unprofitable routes."""
    c = tuple([1] * 256)
    sparse = plans.evaluate((c, c))
    assert sparse["choice"] == plans.BASE.name and sparse["unique"] == 1
    assert all(
        v["saved"] < 0 for k, v in sparse["totals"].items() if k != plans.BASE.name
    )
    c = tuple([16] * 8 + [0] * 248)
    split = plans.evaluate((c, c))
    assert split["choice"] == "even_2_1"
    assert split["indices"] == [0, 0]
    a = split["rows"][0][plans.BASE.name]
    b = split["rows"][0][split["choice"]]
    assert b["groups"] == 8 and a["writes"] == b["writes"] == 128 * 512 * 4
    assert b["packed"] * 2 == a["packed"] == 16 * 8 * 128 * 128 * 8
    assert a["header"] == b["header"] == 16 * 8 * 256 * 8 * 16
    assert a["right"] * 2 == b["right"] == 2 * 128 * 8 * 2048 * 9 // 8
    assert a["ids"] * 2 == b["ids"] == 2 * 128 * 8 * 4
    assert b["metadata"] - a["metadata"] == 16 * 8 * 256 * 16
    assert not split["adopt"] and not split["launch_authorized"]
    assert plans.evaluate((c, tuple([1] * 256)))["choice"] == plans.BASE.name


def test_refuse_partial_routes_aliases_and_asymmetric_owners(monkeypatch):
    ranks = bytes(range(8)) * 17
    c = plans.from_ranks(ranks)
    assert c == tuple([17] * 8 + [0] * 248)
    for invalid in [b"", ranks[:-1], bytes(8), ranks * 33, bytearray(ranks)]:
        with pytest.raises(ValueError):
            plans.from_ranks(invalid)
    for invalid in [
        (),
        c[1:],
        (True,) + c[1:],
        (18, 16) + c[2:],
        (16,) + c[1:],
        c + (0,),
        list(c),
    ]:
        with pytest.raises(ValueError):
            plans.evaluate((invalid,))
    for args in [
        ("single", 2, 1),
        ("even", 4, 1),
        ("odd", 2, 0),
        ("suffix", True, 1),
        ("suffix", 8, True),
        ("unknown", 2, 1),
    ]:
        with pytest.raises(ValueError):
            plans.Strategy(*args)
    old = plans._members
    monkeypatch.setattr(
        plans, "_members", lambda t, n, i, s: (i,) if i == 0 else old(t, n, i, s)
    )
    with pytest.raises(ValueError):
        plans.assign(c, plans.Strategy("even", 2, 1))
