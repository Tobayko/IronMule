"""A dispatch count must never substitute for checking each exact request."""

import pytest

from lab.portable_gpu import dream_pipeline444 as inspect
from lab.portable_gpu.dream_pipeline442_correction import bank_map, corrected


def test_output_format_is_a_complete_bank_permutation_not_a_partial_relabeling():
    assert bank_map() == 1024
    old = b"base+(l<2 ? 0 : 512)"
    right = b"base+(l<2 ? 512 : 0)"
    assert corrected(old) == right
    for bad in (old + old, right, b"base+0", old + right):
        with pytest.raises(ValueError):
            corrected(bad)


def test_full_automatic_width_boundaries_and_negative_guard_interventions():
    for width in (8, 16):
        for count in range(1, 513):
            actual, called, tiles, active = inspect.planned(count, 0, width)
            expected = 8 if (count + 31) // 32 <= 8 else 16
            assert actual == called == expected
            assert tiles == 256 + ((count * 8 - 1) // expected + 1)
            assert active == (2 <= count <= 256 if width == 8 else count == 298)
        for case in range(1, 30):
            for n in inspect.PANEL:
                _, chosen, _, active = inspect.planned(n, case, width)
                if case == 26:
                    assert chosen != (8 if n <= 256 else 16)
                assert active == (
                    case in {1, 25, 27}
                    and ((n < 298 and width == 8) or (n == 298 and width == 16))
                )
    for values in (
        (True, 0, 8),
        (2, 0.0, 8),
        (26, True, 16),
        (50, 1, 8),
        (149, 30, 16),
        (1, 0, 8.0),
        (513, 0, 16),
    ):
        with pytest.raises(ValueError):
            inspect.planned(*values)


def test_equal_total_fallback_count_does_not_hide_wrong_stream_or_symbol(monkeypatch):
    # Synthetic text only. Force the parsed order independently of its symbol lookup.
    monkeypatch.setattr(
        inspect, "standard", lambda raw: {8: "original8", 16: "original16"}
    )
    monkeypatch.setattr(inspect, "arm_config", lambda arm: (16, 42048, "injected"))
    lines = []
    for n in range(1, 513):
        for action in range(30 if n in (2, 26, 55, 110, 149, 256, 298) else 1):
            auto = 8 if n <= 256 else 16
            width = 24 - auto if action == 26 else auto
            tiles = 256 + (8 * n + width - 1) // width + (action == 23)
            active = n == 298 and action in {0, 1, 25, 27}
            symbol = "injected" if active else "original" + str(width)
            lines.append(
                f"{n} {action} {auto} {width} {tiles} 129 {tiles} 8 1 32 8 1 {40992 if width == 8 else 42048} {int(action == 27)} {symbol}\n"
            )
    raw = "".join(lines).encode()
    report = inspect.inspect({}, "test", raw)
    assert (
        report["calls"] == 715
        and report["specialized"] == 4
        and not report["actual_device"]
    )
    swapped = (
        raw.replace(b"injected", b"tmp", 1)
        .replace(b"original16", b"injected", 1)
        .replace(b"tmp", b"original16", 1)
    )
    assert raw.count(b"injected") == swapped.count(b"injected")
    for bad in (
        swapped,
        raw.replace(b" 1 injected", b" 0 injected", 1),
        raw[:-1],
        raw.replace(b" 40992 ", b" 42048 ", 1),
        raw.replace(b" 129 ", b" 128 ", 1),
        raw.replace(b" 8 1 32 ", b" 8 1 16 ", 1),
        raw + lines[-1].encode(),
        raw.replace(b"\n", b"\r\n"),
    ):
        with pytest.raises(ValueError):
            inspect.inspect({}, "test", bad)
