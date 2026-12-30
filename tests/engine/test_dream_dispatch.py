"""Synthetic ABI negatives only. No driver, trusted GPU evidence or promotion."""

import struct
import uuid
from fractions import Fraction
from random import Random

import numpy as np
import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_dispatch_audit as audit

memory = audit.memory
review = memory.review
learn = memory.learn
trace = audit.trace
code = trace.code
nonce = bytes(range(32))


@pytest.fixture(scope="module")
def frame():
    tables = []
    for seed in range(1, 4):
        rng = Random(seed)
        ids = bytes(
            x for t in range(298) for x in rng.sample(range(256 if t < 56 else 186), 8)
        )
        tables.append(trace.memory.predict.table(ids)[0])
    return np.array(tables, dtype="<i4").tobytes()


def test_geometry_and_actual_inner_template_are_separate(frame):
    narrow = trace.expected("async8", frame, nonce)
    wide = trace.expected("async16", frame, nonce)
    assert not narrow[:, 1].any()
    assert (
        len(
            {
                int(narrow[t, phase, 0, 0, 1])
                for t in range(3)
                for phase in (0, 2, 3, 4, 5)
            }
        )
        == 15
    )
    for t, table in enumerate(trace.tables(frame)):
        widths = table[:, 2] - table[:, 1]
        assert set(map(int, widths)) == set(range(17))
        assert list(narrow[t, 0, 0, :, 3]) == [
            0 if w == 0 else 8 if w <= 8 else 16 for w in widths
        ]
        assert np.all(wide[t, 0, 0, widths > 0, 3] == 16)
        assert np.array_equal(narrow[t, 0, :, :, 3:], narrow[t, 5, :, :, 3:])
        assert np.array_equal(
            narrow[t, 3, :, :, 3:],
            np.roll(
                narrow[t, 0, :, :, 3:], -(1 + (nonce[29 + t] + 97 * t) % 404), axis=1
            ),
        )
        assert np.array_equal(narrow[t, 0, 7, :, 9], (widths > 0) * 448)
    with pytest.raises(ValueError):
        trace.verify(narrow.tobytes(), "masked8", frame, nonce)
    with pytest.raises(ValueError):
        trace.verify(wide.tobytes(), "async8", frame, nonce)


def test_seam_reordering_padding_and_excess_ownership_fail(frame):
    for col in (0, 1, 2, 3):
        data = np.frombuffer(frame, "<i4").reshape(-1, 4).copy()
        data[4, col] ^= 1
        with pytest.raises(ValueError):
            trace.tables(data.tobytes())
    for bad in (frame[:-4], frame + b"1234", bytes(len(frame))):
        with pytest.raises(ValueError):
            trace.tables(bad)
    with pytest.raises(ValueError):
        trace.epoch(bytes(32), 0, 1)


def test_six_individually_necessary_channels_and_stale_capture(frame):
    clean = trace.expected("async8", frame, nonce)
    rows = learn.outcomes(clean.tobytes(), learn.train(clean.tobytes()))
    for i, r in enumerate(rows[:6]):
        assert r["detected"] == [j == i for j in range(6)]
    assert all(any(r["detected"]) for r in rows)
    assert not rows[9]["histogram"]
    for raw in (clean.tobytes()[:-1], clean.tobytes() + b"\x00"):
        with pytest.raises(ValueError):
            trace.compare(raw, clean)
    with pytest.raises(ValueError):
        trace.verify(clean.tobytes(), "async8", frame, bytes(reversed(nonce)))


def test_online_history_is_censored_and_spending_is_bounded():
    prior = [Fraction(1, 2)] * 6
    queried = []

    def lookup(i):
        queried.append(i)
        return bool(i % 2)

    for method in ("cold", "dream", "grid"):
        history = []
        for _ in range(12):
            queried.clear()
            pair, bits = learn.reveal(history, method, prior, lookup)
            assert tuple(queried) == pair and len(set(pair)) == 2
            history.append((pair, bits))
        with pytest.raises(ValueError):
            learn.reveal(history, method, prior, lookup)
    with pytest.raises(ValueError):
        learn.choose([((0, 0), (True, True))])
    with pytest.raises(ValueError):
        learn.choose([((0, 1), (True, 1))])


def test_calibration_without_utility_cannot_enable_search_shortcut():
    report = {
        "mean_brier": {"dream": "1/6", "pooled": "1/5", "half": "1/4"},
        "caught": {"dream": 8, "cold": 8, "grid": 4},
        "random_expected": "20/3",
        "prior_supported": False,
        "all_channels": 12,
    }
    decision = memory.decide(report)
    assert (
        decision["calibration_utility_conflict"] and decision["selection_prior_retired"]
    )
    assert not decision["shortcuts_allowed"] and not any(
        decision[k] for k in memory.p.plan.DENY
    )
    with pytest.raises(ValueError):
        memory.decide({**report, "prior_supported": True})


def test_exact_uniform_budget_and_order_controls(frame):
    blob = trace.expected("async8", frame, nonce).tobytes()
    rows = learn.outcomes(blob, learn.train(blob))
    score = learn.score(rows, learn.fit(rows))
    exact = sum(
        1 - Fraction((6 - k) * (5 - k), 30) for k in (sum(r["detected"]) for r in rows)
    )
    assert Fraction(score["random_expected"]) == exact
    effects = review.sensitivity(rows, score)
    assert effects["scenarios"] == 144 and effects["new_trials"] == 0
    assert all(
        v["wins"] + v["ties"] + v["losses"] == 144
        for v in effects["contrasts"].values()
    )
    with pytest.raises(ValueError):
        review.sensitivity(rows, {**score, "queries": 23})


def test_held_out_host_fixture_never_serves_as_device_identity():
    host = {
        "gpu": "NVIDIA RTX A6000",
        "cc": "8.6",
        "device_sha256": sha(b"fake"),
        "driver": "fixture",
        "cpu": "cpu",
        "vram_mib": 48000,
    }
    nonces = {m: bytes([i + 1]) * 32 for i, m in enumerate(code.MODES)}
    assert audit.identity(host, host, nonces) == host["device_sha256"]
    for key, value in (
        ("driver", "changed"),
        ("device_sha256", sha(b"else")),
        ("cc", "8.9"),
        ("gpu", "another"),
    ):
        with pytest.raises(ValueError):
            audit.identity(host, {**host, key: value}, nonces)
    for val in (nonces["masked8"], trace.challenge(0), trace.challenge(5), bytes(32)):
        with pytest.raises(ValueError):
            audit.identity(host, host, {**nonces, "async8": val})


def test_complete_wire_layout_and_corruption(frame):
    # A circuit test. All values and the UUID are explicitly synthetic.
    fake = uuid.UUID(int=42)
    key = sha(("GPU-" + str(fake)).encode())
    ref = np.tile(np.linspace(-1, 1, 2384, dtype="<f4")[None, :, None], (3, 1, 512))
    observed = trace.expected("async8", frame, nonce)
    buffer = bytearray(fake.bytes + struct.pack("<I", 0x57443131) + nonce)
    for t in range(3):
        buffer.extend(ref[t].tobytes())
        for phase in range(6):
            buffer.extend(observed[t, phase].tobytes())
            if phase == 1:
                buffer.extend(
                    struct.pack(
                        "<9I", code.TAGS["async8"], 2, 405, 8, 1, 32, 8, 1, 42048
                    )
                )
                continue
            values = np.empty_like(ref[t])
            values[trace.scatter(t, phase, nonce)] = ref[t]
            buffer.extend(values.tobytes())
    assert len(buffer) == trace.WIRE

    def verify(host=key):
        return trace.parse(bytes(buffer), "async8", frame, nonce, host, ref)

    result = verify()
    assert result["trace"] == sha(observed.tobytes())
    assert (
        result["diagnostic_only"]
        and not result["timing_eligible"]
        and not any(result[k] for k in memory.p.plan.DENY)
    )
    with pytest.raises(ValueError, match="device"):
        verify(sha(b"other"))
    graph = 52 + 2 * trace.OUTPUT + 2 * trace.TRACE
    for offset in (52 + trace.OUTPUT, graph - 1, graph + 8, graph + 36):
        buffer[offset] ^= 1
        with pytest.raises(ValueError):
            verify()
        buffer[offset] ^= 1
    # One ULP passes tolerance but must fail bitwise scatter replay equality.
    buffer[-4] ^= 1
    with pytest.raises(ValueError, match="nonidentical"):
        verify()


def test_batch_requires_distinct_receipts_all_arms_and_matching_output(monkeypatch):
    builds = {m: {"binary": m} for m in code.MODES}
    entries = [(m, m, m) for m in code.MODES]
    tokens = {m: m for m in code.MODES}

    def fake(raw, *unused):
        return {"trace": raw, "logical": "same" if raw != "drift" else "changed"}

    monkeypatch.setattr(trace, "parse", fake)

    def run(items):
        return audit.validate_set(items, builds, None, None, None, tokens)

    assert run(entries)["diagnostic_only"]
    for bad in (
        entries[:-1],
        entries + entries[:1],
        entries[:-1] + [("async8", "other", "wrong")],
        entries[:-1] + [("async8", "async8", "drift")],
        entries[:-1] + [("async8", "async8", "masked8")],
    ):
        with pytest.raises(ValueError):
            run(bad)
