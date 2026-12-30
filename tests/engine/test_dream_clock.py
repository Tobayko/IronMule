"""Small CPU-only accounting and censoring counterexamples for archived probes."""

from decimal import Decimal
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_clock as clock
from lab.portable_gpu import dream_learning as learn


def _screen():
    rows = [{}]
    for stripe, packed in reversed(learn.ACTIONS):
        rows.append(
            {
                "plan": {"stripe_map": [stripe] * 3, "packed": packed},
                "sample": {
                    "elapsed": [stripe] * 10,
                    "decode": [10000],
                    "mixed": {
                        "elapsed": [0.1, 0.2],
                        "stagger": {"elapsed": 1 + packed},
                    },
                },
            }
        )
    return {"rows": [*rows, {"ignored": "reverse"}]}


def test_clock_recovers_actions_by_identity_and_charges_each_wave_once():
    expected = tuple(Decimal("1.3") + 10 * s + p for s, p in learn.ACTIONS)
    assert clock._costs(_screen()) == expected
    for value in (0, -1, None, True, float("nan"), float("inf")):
        bad = _screen()
        bad["rows"][6]["sample"]["elapsed"][9] = value
        with pytest.raises(ValueError):
            clock._costs(bad)
    bad = _screen()
    bad["rows"][3] = bad["rows"][4]
    with pytest.raises(ValueError):
        clock._costs(bad)


def test_overrun_reveals_no_partial_result_and_cannot_skip_to_a_cheap_arm():
    class Opened(dict):
        def __getitem__(self, index):
            assert index in (0, 1)
            return super().__getitem__(index)

    paid = Opened({0: [1] * 8, 1: [2] * 8})
    costs = tuple(map(Decimal, ("0.1", "0.1", "0.200000001", "0.01", "0.01", "0.01")))
    assert clock._open(learn.fit([]), paid, costs, Decimal("0.4"), "dream") == (
        (0, 1),
        Decimal("0.2"),
        True,
    )


def test_exact_deadline_matches_fixed_count_for_every_controller():
    first = [[n] * 8 for n in (71, 83, 52, 61, 75, 31)]
    reverse = [[n] * 8 for n in (42, 31, 43, 59, 80, 33)]
    model = learn.fit([])
    plan = clock._plans(model, first, (Decimal("0.1"),) * 6)
    assert plan[0] == Decimal("0.4")
    traces, _ = plan[1]["random"]
    assert len(traces) == 120 and all(
        len(order) == 4 and order[0] == 0 for order, _, _ in traces
    )
    paid = clock._score(plan, reverse)
    fixed = learn.score(learn.searches(model, first, 4), reverse)
    assert set(paid) == set(fixed)
    for name, row in paid.items():
        assert row["opened"] == 4 and row["timed_out"] == 0
        assert row["spent_ms"] == row["completed_ms"] == 0.4
        for key, value in fixed[name].items():
            assert row[key] == pytest.approx(value)


def test_uniform_weights_include_every_unfinished_path_and_anchor_only():
    first = [[n] * 8 for n in range(6, 0, -1)]
    reverse = [[n] * 8 for n in range(1, 7)]
    costs = tuple(map(Decimal, (1, 4, 1, 1, 1, 1)))
    results = clock._score(clock._plans(learn.fit([]), first, costs), reverse)
    # 1 is too slow. It occurs in each of the five positions with probability 1/5.
    random = results["random"]
    assert random["opened"] == pytest.approx((1 + 2 + 3 + 4 + 4) / 5)
    assert random["timed_out"] == pytest.approx(3 / 5)
    assert random["spent_ms"] == 4
    assert random["completed_ms"] == random["opened"]
    assert random["best"] == pytest.approx(1 / 5)
    for name in ("dream", "grid", "no_meta", "no_targeting"):
        row = results[name]
        assert row["timed_out"] == row["opened"] == row["completed_ms"] == 1
        assert row["spent_ms"] == 4
        assert row["absolute_log_error"] is None
        assert row["worse_than_anchor"] == row["excess_log_cost"] == 0


def test_recheck_pins_the_clock_to_the_same_pairs_and_receipts(monkeypatch):
    stamps = [10, 20, 30, 40]
    test = [[[[i] * 8 for i in range(1, 7)]] * 2 for _ in stamps[1:]]
    files = {}
    for name, stamp in zip(clock.load_advice._BUNDLES[1:], stamps[1:], strict=True):
        stream = BytesIO()
        with ZipFile(stream, "w") as archive:
            archive.writestr(f"{stamp}/screen.json", encode(_screen()))
        files[name] = stream.getvalue()
    raw = encode({"scope": {}, "transfers": {k: sha(v) for k, v in files.items()}})
    files["measurement.json"] = raw
    monkeypatch.setattr(
        clock.generation_bundle, "_read", lambda path, *_: files[path.name]
    )
    monkeypatch.setattr(
        clock.history, "_read_study", lambda *a, **kw: ("device", stamps, None, test)
    )
    monkeypatch.setattr(learn.mirror, "extract", lambda *_: test[0])
    calls = []

    def visit(name, index, study, screen, pair):
        calls.append((name, index))
        assert pair == test[0] and screen == _screen()
        # A downstream reader cannot change the measured matrix or the next receipt.
        study.clear()
        pair.clear()

    device, elapsed = clock._clock(Path("."), "tail", sha(raw), test, on_block=visit)
    assert device == "device" and len(elapsed) == 3 and len(test[0]) == 2
    assert calls == [("tail", 1), ("tail", 2), ("tail", 3)]
    with pytest.raises(ValueError, match="paired observations"):
        clock._clock(Path("."), "tail", sha(raw), test[:-1])
    with pytest.raises(ValueError, match="changed study"):
        clock._clock(Path("."), "tail", "a" * 64, test)
    files["last.zip"] += b"trailing"
    with pytest.raises(ValueError, match="clock receipt"):
        clock._clock(Path("."), "tail", sha(raw), test)
