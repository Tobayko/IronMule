"""The permutation's inverse must be challenged using independent bytes."""

import pytest

from lab.portable_gpu import dream_period681_host as study


def test_reverse_receives_an_independently_permuted_position_plane():
    pinned = study.program.period.choices()[:2]
    base = study.old.synthetic()
    assert len(base) == study.LIMIT * study.PLANE
    assert b"dst" not in study.emit(pinned)
    for n, (tag, q, r) in enumerate(study.jobs(pinned, base, -1)):
        direction = n & 1
        candidate = pinned[n // 2]
        assert q[:8] == b"IMQ4K002" and q[8] == direction
        assert q[32:96] == candidate.fingerprint.encode() and len(q) == len(r) + 128
        if direction:
            assert r == base
        else:
            assert q[128:] == base
        for pos in (0, 1, 7, 8, 9, 10, 17, 18, 19, 36863):
            dest = candidate.translate(pos, reverse=bool(direction))
            assert r[16 * dest : 16 * dest + 16] == q[128 + 16 * pos : 144 + 16 * pos]
        assert tag.endswith("r" + str(direction))
    for k in (-1, 0, 1, 2):
        tags = [name.split("x", 1)[1] for name, _, _ in study.jobs(pinned, base, k)]
        assert tags[0] == ("0r0", "0r1", "1r0", "1r1")[k + 1]


def test_reject_foreign_layout_before_transformation_and_unique_wire_faults():
    options = study.program.period.choices()
    data = bytes(study.PLANE)
    for value in (b"", data[1:], data + b"z", bytes(study.old.SIZE + study.PLANE)):
        with pytest.raises(ValueError):
            study.wrap(options[0], True, value)
    for p in (study.program.period.ORIGINAL, options[2]):
        with pytest.raises(ValueError):
            study.wrap(p, False, data)
        with pytest.raises(ValueError):
            study.independent(p, data)
    with pytest.raises(ValueError):
        study.emit(options[:2][::-1])
    controls = list(study.adversaries(options[:2]))
    assert len({name for name, _, _ in controls}) == 26
    # Replacing the leading digest byte may leave a shared prefix but full packets remain distinct.
    assert len({study.sha(v) for _, v, _ in controls}) == 26 and all(
        r == study.REJECT for _, _, r in controls
    )
