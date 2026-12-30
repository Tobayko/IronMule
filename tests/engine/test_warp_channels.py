"""A plausible lane number or an equal numeric value cannot substitute for provenance."""

import pytest

from lab.portable_gpu.dream_warp435_channels import Channels

ROWS = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15]
PIN = "d7837588f424aa37e8fa58c9265a8de25de7a70e845cc9dd1ab507a71be665c0"


def _operands(j, phase):
    def pair(h):
        at = 32 + 8 * j + 32 * h
        return tuple(range(at, at + 6)), (
            *range(96 + 8 * j + 4 * h, 100 + 8 * j + 4 * h),
            at + 6,
            at + 7,
        )

    a, b = pair(0), pair(1)
    if phase == -1:
        return tuple(("product", a[q], b[q]) for q in range(2))
    return tuple(("expanded", phase, part) for part in pair(phase))


def _send(rows, side, half):
    return tuple(2 * rows.index((t // 4) % 8 + 8 * side) + half for t in range(256))


def test_unordered_packed_and_expanded_match_exact_disjoint_layout():
    for rows in (ROWS, [*range(0, 16, 2), *range(1, 16, 2)]):
        for mode, phases in [("warp_float2", (1, 0)), ("warp_half2", (-1,))]:
            check = Channels(rows, mode)
            for g in (7, 1, 0, 2, 5, 6, 4, 3):
                for h in (1, 0):
                    for phase in phases:
                        key = check.transfer(
                            _send(rows, h, g // 4), _operands(g % 4, phase)
                        )
                        assert key == ("dm", g, h, phase)
            verdict = check.finish()
            assert verdict["coefficient_bits"] == PIN
            assert verdict["pair_consumers"] == 8192
            assert verdict["logical_sources"] == 4
            assert verdict["words_per_cta"] == 4096 * len(phases)


def test_one_failed_consumer_never_partially_commits_a_delivery():
    check = Channels(ROWS, "warp_half2")
    routing = _send(ROWS, 0, 1)
    bits = _operands(3, -1)
    for position in (0, 24, 155, 255):
        for wrong in (routing[position] ^ 1, routing[position] ^ 2, 32, False, -1):
            with pytest.raises(ValueError):
                check.transfer(
                    (*routing[:position], wrong, *routing[position + 1 :]), bits
                )
    assert not check.events and not check.routes
    check.transfer(routing, bits)
    with pytest.raises(ValueError, match="duplicate"):
        check.transfer(routing, bits)
    with pytest.raises(ValueError, match="skipped"):
        check.finish()


def test_single_rounded_factor_bit_sign_or_conversion_cannot_be_substituted():
    f = Channels(ROWS, "warp_float2")
    p = Channels(ROWS, "warp_half2")
    route = _send(ROWS, 1, 0)
    _, a, b = _operands(2, -1)[0]
    for wrong in [
        ("product", b, a),
        ("product", (*a[:-1], a[-1] ^ 1), b),
        ("signed", a, b),
        ("expanded", 0, a),
        ("product", a, a),
    ]:
        with pytest.raises(ValueError):
            p.transfer(route, (wrong, None))
    for wrong in [
        ("product", a, b),
        ("expanded", 0, b),
        ("expanded", 1, a),
        ("half", a),
    ]:
        with pytest.raises(ValueError):
            f.transfer(route, (wrong, None))
