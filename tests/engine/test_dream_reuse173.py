"""Falsify the address, combinatorial and owner proofs without a GPU."""

import itertools
from collections import Counter

import numpy as np
import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_reuse173 as device
from lab.portable_gpu import dream_reuse174 as reuse
from lab.portable_gpu import dream_sim175 as sim

share = sim.share


def test_grid_partition_covers_every_cta_once():
    for family, y, weight in (("q4", 8, 8192), ("q5", 1, 4096)):
        seen = Counter()
        for jt in range(366):
            rows = device.blocks(family, jt)
            assert sum(v[2] for v in rows) == weight
            seen.update((i, j) for i, j, _ in rows)
        x = 366 if y == 8 else 5856
        assert seen == Counter(itertools.product(range(x), range(y)))
    for jt in (-1, 366, True):
        with pytest.raises(ValueError):
            device.blocks("q4", jt)


def test_archive_and_cpu_pins_before_decoding():
    with pytest.raises(ValueError, match="foreign profile"):
        device.inspect(b"not an archive", b"not a reference")
    with pytest.raises(ValueError, match="foreign CPU"):
        reuse.audit(b"{}")


@pytest.mark.parametrize(
    ("l", "r", "rest"),
    [
        (1, 2, [1, 1, 1, 2, 1]),
        (3, 4, [6, 3, 2, 2, 1]),
        (9, 8, [17, 12, 4, 1]),
        (13, 11, [22, 21, 5]),
    ],
)
def test_exact_bounds_match_exhaustive_stable_token_maps(l, r, rest):
    # Six mandatory experts reduce the remaining search to two picks per token.
    counts = [l + r] * 6 + rest + [0] * (250 - len(rest))
    points = set()
    for vals in itertools.product(*(range(max(c - r, 0), min(l, c) + 1) for c in rest)):
        if sum(vals) != 2 * l:
            continue
        a = [l] * 6 + list(vals) + [0] * (250 - len(rest))
        b = [c - x for c, x in zip(counts, a, strict=True)]
        tokens, _, _, _ = reuse.witness(l, r, a, b)
        owners = [[] for _ in counts]
        for j, row in enumerate(tokens):
            for e in row:
                owners[e].append(j < l)
        points.add(
            (
                sum(len(set(v)) == 2 for v in owners),
                sum(
                    len(set(v[i : i + 8])) == 2
                    for v in owners
                    for i in range(0, len(v), 8)
                ),
            )
        )
    result = reuse.limits(l, r, counts)
    for k, axis in enumerate(("shared", "mixed")):
        values = [p[k] for p in points]
        assert result[axis] == [min(values), max(values)]


def test_interleaving_would_break_the_one_seam_assumption():
    a, b = list(reuse.examples())[2]
    tokens, table, *_ = reuse.witness(55, 55, a, b)
    interleaved = [
        row for pair in zip(tokens[:55], tokens[55:], strict=True) for row in pair
    ]
    _, _, dst, _ = reuse.shape.scatter(interleaved, table)
    # Real owners alternate, yet the submitted array alone suggests contiguous slots.
    actual = sum(len({(d // 8) % 2 for d in dst[lo:hi]}) == 2 for _, lo, hi, _ in table)
    assert actual == 110
    assert reuse.census(table, dst, 55, 55)["mixed"] <= 22


@pytest.fixture(scope="module")
def compact():
    key = sha(b"independent challenge")
    size = share.wire.words(110, 8)
    raw = np.zeros((39, size), dtype="<i4")
    for j, row in enumerate(raw):
        row[:8] = [share.wire.MAGIC, j, 110, 8, 256, 366, 880, size]
        row[8:16] = np.frombuffer(bytes.fromhex(key), dtype="<i4")
    return key, sim.fill(raw.tobytes()), [[3, 0, 55], [4, 0, 55]]


def test_table_is_identical_while_block_ownership_changes(compact):
    rows = share.project(compact[1], compact[0], compact[2])
    assert len({r["table"] for r in rows}) == 1
    assert len({r["routing"] for r in rows}) == 3
    assert {r["repeated_logical_q4_blocks"] for r in rows} == {88 * 8192}
    assert [(r["shared_separate"], r["mixed_q4_ctas"]) for r in rows] == [
        (0, 0),
        (22, 0),
        (0, 176),
    ] * 13


def test_foreign_rank_stride_or_identity_cannot_pass(compact):
    key, raw, plan = compact
    for pos in (4, 8, 16, 16 + 366 * 4, -1):
        changed = np.frombuffer(raw, "<i4").copy().reshape(39, -1)
        changed[-1, pos] ^= 1
        with pytest.raises(ValueError):
            share.project(changed.tobytes(), key, plan)
    for frame, challenge, pair in (
        (raw[:-4], key, plan),
        (raw, "0" * 64, plan),
        (raw, key, plan[:1] * 2),
        (raw, key, [[1, 0, 55], [2, 1, 55]]),
    ):
        with pytest.raises(ValueError):
            share.project(frame, challenge, pair)


def test_supervisor_veto_and_drift_poison_the_projection(monkeypatch):
    # Exercise the new callback in isolation from the enclosing V155 observer.
    def bind(instance, scope, label, ref, catalog, report, retain):
        instance.ref = ref
        instance.accept = retain

    monkeypatch.setattr(share.edges.Capture, "__init__", bind)
    monkeypatch.setattr(share.edges, "receipt", lambda *args: "parent")
    monkeypatch.setattr(share, "describe", lambda *args: {"split": args[-1].decode()})

    def build(retain):
        return share.Capture({}, "label", {}, {}, {}, retain)

    def seal(i, role, *args):
        return share.receipt({}, "label", i, *args)

    def add(capture, i, body):
        return capture.accept(i, "B", b"", b"", b"", body, b"")

    denied = build(lambda *args: "parent")
    with pytest.raises(ValueError, match="unsealed"):
        add(denied, 1, b"a")
    assert not denied.share_pins
    cap = build(seal)
    assert add(cap, 1, b"a") == "parent"
    with pytest.raises(ValueError, match="inconsistent split"):
        add(cap, 3, b"b")
    assert len(cap.share_pins) == 1
