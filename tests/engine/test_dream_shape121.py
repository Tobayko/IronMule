"""Oracles for physically attainable top-eight fixtures and routed broadcasts."""

from collections import Counter
from copy import deepcopy
from itertools import combinations_with_replacement

import numpy as np
import pytest

from lab.portable_gpu import dream_broadcast124 as b
from lab.portable_gpu import dream_shape121 as s
from lab.portable_gpu import profile_routes


def test_tile_envelope_is_tight_for_every_small_partition():
    # Exhaustive integer partitions, no reliance on either endpoint formula.
    for n in range(1, 9):
        for busy in range(1, 8):
            groups = {}
            for c in combinations_with_replacement(range(1, n + 1), busy):
                slots = sum(c)
                if slots % n:
                    continue
                for tile in range(1, 6):
                    active = sum(len(range(0, x, tile)) for x in c)
                    groups.setdefault((slots // n, tile), set()).add(active)
            for (k, tile), values in groups.items():
                lo, hi = s.bounds(n, busy, k=k, tile=tile)
                assert set(range(lo, hi + 1)) == values


def test_every_target_endpoint_is_attainable_without_changing_fanout():
    for m in range(8, 257):
        a, bound = s.bounds(110, m)
        for t in (a, bound, (a + bound) // 2):
            c = s.construct(110, m, t)
            assert len(c) == 256 and sum(c) == 880 and max(c) <= 110
            assert sum(x > 0 for x in c) == m
            assert sum(len(range(0, x, 8)) for x in c) == t
    assert s.bounds(110, 110) == (110, 206)
    assert s.bounds(110, 256) == (256, 334)
    for n, m, t in [
        (110, 7, 110),
        (1, 9, 9),
        (110, 256, 335),
        (True, 8, 8),
        (110, 8, 112.0),
    ]:
        with pytest.raises(ValueError):
            s.construct(n, m, t)


def test_native_table_checker_agrees_on_unseen_and_target_shapes():
    # 39 independent valid maps are needed for the unmodified mapper reader.
    for n in (98, 110, 122, 127):
        tables, ids = [], []
        for m in range(92, 131):
            a, z = s.bounds(n, m)
            c = s.construct(n, m, a + (17 * m) % (z - a + 1))
            packets = s.packet(n, c)
            s.verify(n, c, packets)
            tables.append(packets[1])
            ids.append(packets[2])
        profile_routes._validate(
            np.asarray(tables, dtype="<i4"), np.asarray(ids, dtype="<i4"), n, 8
        )


def test_old_fixtures_and_actual_mapping_differ_on_empty_records_only():
    for n in s.ROWS:
        for i, c in enumerate(s.patterns(n)):
            old = s.panel_table(n, c)
            current = s.packet(n, c)[1]
            for j, (left, right) in enumerate(zip(old, current, strict=True)):
                if left != right:
                    assert j >= n and not c[j - n] and left == [0] * 4
                    assert right[0] == j - n and right[1] == right[2]
            if n != 29:
                assert old == s.panel.cases(n)[i].tolist()


def test_same_grid_and_same_active_tile_count_do_not_establish_support():
    c = s.construct(110, 126, 161)
    assert s.features(110, s.patterns(110)[2])["active"] == 161
    assert s.support(110, c)["status"] == "outside"
    assert "busy" in s.support(110, c)["outside"]
    assert s.support(98, s.construct(98, 98, 98))["status"] == "missing_width"
    for r in (s.support(110, c), s.support(110, s.patterns(110)[0])):
        assert r["timing_forecast"] is None and not r["eligible"]


def test_permutation_preserves_token_rank_and_detects_weight_drift():
    c = s.construct(110, 138, 175)
    ctrl = s.packet(110, c)
    counts, moved = s.permute(110, c)
    assert Counter(c) == Counter(counts)
    assert all(
        [(37 * x + 83) % 256 for x in before] == after
        for before, after in zip(ctrl[0], moved[0], strict=True)
    )
    assert moved[2] != ctrl[2]
    base = b.challenge(110, c)
    assert base["canonical"]["tags"] == base["permuted"]["tags"]
    assert base["canonical"]["input"] != base["permuted"]["input"]
    assert (
        b.project(110, counts, moved, list(range(256)))["tags"]
        != base["canonical"]["tags"]
    )


def test_seams_ranks_destinations_and_inverse_fail_separately():
    c = s.construct(110, 126, 161)
    original = s.packet(110, c)
    for field in range(4):
        packet = deepcopy(original)
        if field == 0:
            packet[0][0][0] = packet[0][0][1]
        elif field == 1:
            packet[1][0][1] += 1
        else:
            packet[field][0] = packet[field][1]
        with pytest.raises(ValueError):
            s.verify(110, c, packet)
    # Bijection preserved, token order inside the first expert is not.
    packet = deepcopy(original)
    dst, inv = packet[2:]
    dst[0], dst[1] = dst[1], dst[0]
    inv[dst[0]], inv[dst[1]] = 0, 1
    with pytest.raises(ValueError, match="unstable scatter"):
        s.verify(110, c, packet)


def test_q8_all_planes_and_inverse_broadcast_are_required():
    c = s.construct(110, 126, 161)
    p = s.packet(110, c)
    raw = b.compact(p)
    assert len(raw) == 16 * 880 * 144
    for i in (0, 2, 16, 16 * 880 * 144 - 1):
        changed = bytearray(raw)
        changed[i] ^= 1
        with pytest.raises(ValueError, match="DS4"):
            b.validate(110, c, p, bytes(changed))
    # Swap whole valid DS4 blocks across distinct tokens, preserving sums.
    assert p[2][0] // 8 != p[2][1] // 8
    with pytest.raises(ValueError, match="token broadcast"):
        b.validate(110, c, p, raw[144:288] + raw[:144] + raw[288:])
    with pytest.raises(ValueError, match="extent"):
        b.validate(110, c, p, raw[:-1])


def test_historical_permutation_is_bijective_but_not_a_stable_expert_sort():
    rows = [b.archived(n, i) for n in s.ROWS for i in range(3)]
    assert sum(r["distinct"] for r in rows) == 16
    assert not any(r["stable"] for r in rows)
    assert [r["duplicates"] for r in rows if r["n"] == 110] == [44, 0, 0]
