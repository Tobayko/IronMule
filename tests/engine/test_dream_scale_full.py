"""Reject fallback changes even when the phase entry looks plausible."""

from types import SimpleNamespace

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_scale_full as check


def test_only_the_local_label_ordinal_can_differ_from_the_compact_probe():
    symbol = "phase_entry"
    prefix = b".entry phase_entry("
    compact = prefix + b") { $L__BB2_0: bra $L__BB2_1; }"
    candidate = compact.replace(b"$L__BB2_", b"$L__BB0_")
    extra = b".entry ".join(f"fallback_{n}()".encode() for n in range(128))
    full = candidate + b".entry " + extra

    def entry(text, key):
        assert key == ".text." + symbol
        return text.split(b".entry fallback", 1)[0]

    previous = SimpleNamespace(
        family=SimpleNamespace(OTHERS=sha(extra)),
        image=SimpleNamespace(im=SimpleNamespace(entry=entry)),
    )

    def verify(text, sample):
        return check._declaration(text, sample, ".text." + symbol, previous)

    assert verify(full, compact) == candidate
    for damaged in (
        full[:-1],
        full + b".entry extra()",
        full.replace(b"fallback_3()", b"fallback_2()"),
        full.replace(b"_0: bra", b"_1: bra"),
        full.replace(b"phase_entry", b"unrelated"),
    ):
        with pytest.raises(ValueError):
            verify(damaged, compact)
    with pytest.raises(ValueError):
        verify(full, compact.replace(b"BB2_", b"BB3_"))
