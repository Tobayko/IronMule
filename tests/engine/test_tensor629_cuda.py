"""Verify independent interventions against the original physical lane map."""

from dataclasses import replace
from itertools import product

import pytest

from lab.portable_gpu import dream_tensor629_cuda as study


def test_weights_same_displacements_and_count_full_fragments():
    assert study.fragments() == 1024
    for a in study.arms():
        p = study.proof(a)
        assert not p["service"] and not p["grant"]
        assert p["slots"] == p["fragments"] == 1024
        edits = list(study.edits(a))
        assert not any(
            "odd554" in text or "cp.async" in text
            for x, y, _ in edits
            for text in (x, y)
        )
        assert sum(n for src, _, n in edits if src == study.BASE) == 2 * int(a.fragment)
        assert sum(n for src, _, n in edits if src == "tid%8") == 8 * int(
            a.cell.unsigned
        )
        assert sum(n for src, _, n in edits if src == study.offset.DIV) == 1
    for warp, lane, pair in product(range(8), range(32), range(4)):
        first = warp * 16 + lane % 16
        slot = (2 * pair + lane // 16) ^ (first & 7)
        assert (first, slot) == (
            16 * warp + (lane & 15),
            (2 * pair + (lane >> 4)) ^ (lane & 7),
        )


def test_interventions_form_full_cross_and_cannot_relabel_failure():
    entries = [p.wire() for p in study.arms()]
    assert {
        tuple(row[k] for k in ("fragment", "multiply", "mask")) for row in entries
    } == set(product((True, False), repeat=3))
    for a in study.arms():
        for k in a.wire()["matched"]:
            prior = study.offset.Variant(int(k))
            assert (
                prior.multiply == a.cell.multiply and prior.unsigned == a.cell.unsigned
            )
        with pytest.raises(ValueError):
            study.select({a.key: {"preflight": True}})
        with pytest.raises(ValueError):
            study.restore(a, "altered")
        with pytest.raises(ValueError):
            replace(a, index=True)
