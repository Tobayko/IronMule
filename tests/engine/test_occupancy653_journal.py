"""No-work layers still require proof, a fresh clock and a complete receipt."""

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_occupancy653_journal as journal


def test_an_unaffected_layer_is_never_an_implicit_success():
    session = {
        "time_domain": "monotonic_ns",
        "seed": sha(b"session"),
        "binary": sha(b"worker"),
        "views": {k: sha(k.encode()) for k in journal.batch.KERNEL},
        "start": 10,
        **journal.SHADOW,
    }
    prior = sha(b"prior")
    stamp = {"proof": {"index": 106, "words": 0, "expected": sha(b"")}, "jobs": []}
    entry = journal.opening(session, stamp, prior, 12)
    raw = encode(entry) + b"\n"
    seal = journal.seal(stamp, sha(b""), raw, sha(encode(entry)), 0, 13)

    def verify(
        data=raw, marker=seal, workers=None, monitors=None, last=11, chain=prior
    ):
        return journal.layer(
            stamp,
            session,
            chain,
            last,
            {1, 2} if workers is None else workers,
            data,
            marker,
            [] if monitors is None else monitors,
        )

    assert verify() == (sha(encode(seal)), 13, {1, 2})
    for i in range(len(raw)):
        with pytest.raises(ValueError):
            verify(data=raw[:i])
    for key in ("elapsed_ns", "children", "index", "words", "end"):
        with pytest.raises(ValueError):
            verify(marker=seal | {key: seal[key] - 1})
    for change in (
        {"monitors": [b""]},
        {"last": 12},
        {"chain": sha(b"other")},
        {"data": raw + raw},
        {"marker": seal | {"service": True}},
    ):
        with pytest.raises(ValueError):
            verify(**change)


def test_resealed_duplicate_keys_and_invalid_boundaries_cannot_hide_work():
    for payload in (b'{"n":1,"n":1}', b'{"n": 1}', b"[]", b"null", b"{}", b"-5"):
        if payload == b"{}":
            assert journal.events(payload + b"\n", 0) == [{}]
            with pytest.raises(ValueError):
                journal.events(payload + b"\n", 1)
        else:
            with pytest.raises(ValueError):
                journal.events(payload + b"\n", 0)
    with pytest.raises(ValueError):
        journal.events(b"{}\n", False)
    with pytest.raises(ValueError):
        journal.events(b'{"x":"' + b"a" * 16384 + b'"}\n', 0)


def test_parent_and_transfer_command_names_cannot_cross_their_boundary():
    for i in (0, 2373, 2374, 2677):
        assert journal.tag(i) == f"verify653a{i:04}"
    for i in (-1, 2678, True, 1.0):
        with pytest.raises(ValueError):
            journal.tag(i)
    for i in (-1, 246, False, 4.0):
        with pytest.raises(ValueError):
            journal.filenames(i)
