"""Independent invariants of the J8 Q4_K header gather before device execution."""

import itertools
from copy import deepcopy

import pytest

from lab.portable_gpu import dream_header292 as plan
from lab.portable_gpu import dream_header293 as lowering


def _eval(terms, words):
    out = 0
    for word, move, mask in terms:
        value = words[word]
        shifted = value << move if move >= 0 else value >> -move
        out |= shifted & mask
    return out


def test_all_byte_values_and_bit_origins_survive_the_second_lowering():
    # Probe the new 32-bit programs directly, independently of the 64-bit gather.
    ops = plan.decoder.derive()["ops"]
    terms = plan.lower(ops)
    samples = [
        bytes(i) + bytes([value]) + bytes(11 - i)
        for i in range(12)
        for value in range(256)
    ]
    samples += [bytes((i + a * 53) % 256 for a in range(12)) for i in range(256)]
    expected = plan.decoder.target(b"".join(samples))
    for i, raw in enumerate(samples):
        words = [0] + [int.from_bytes(raw[k : k + 4], "little") for k in (0, 4, 8)]
        actual = b"".join(
            _eval(program, words).to_bytes(4, "little") for program in terms
        )
        assert actual == expected[16 * i : 16 * (i + 1)]
    for i in range(len(ops)):
        for j in range(4):
            priors = deepcopy(ops)
            priors[i][j] ^= 1
            with pytest.raises(ValueError):
                plan.lower(priors)
    with pytest.raises(ValueError):
        plan.lower(ops + ops[:1])


def test_no_cross_row_shuffle_and_no_header_alias_with_gate_or_up():
    terms = plan.lower(plan.decoder.derive()["ops"])
    ex = plan.exchange(terms)
    assert ex["rounds"] == 2
    assert plan.demands(terms) == [[0, 1, 2], [0, 1, 2, 3]]
    for warp in range(8):

        def origins(lane, warp=warp):
            r = (warp * 32 + lane) // 2
            return (r // 8 % 2, (r // 16) * 8 + r % 8)

        have = [
            [(*origins(lane), ex["bases"][lane % 2] + j) for j in (0, 1)]
            for lane in range(32)
        ]
        assert len(set(itertools.chain(*have))) == 64
        for steps in ex["moves"]:
            sent = [have[lane][steps[lane % 2]] for lane in range(32)]
            for lane, row in enumerate(have):
                row.append(sent[lane ^ 1])
        for lane, row in enumerate(have):
            assert row == [(*origins(lane), w) for w in ex["slots"][lane % 2]]
            assert sorted(w for _, _, w in row) == list(range(4))


def test_sector_prediction_counts_instructions_and_unique_bytes_separately():
    # 16-byte alignment does not promise a 32-byte-aligned base.
    for up, gate in itertools.product((0, 16), repeat=2):
        bases = (up, (1 << 25) + gate)

        def address(r, k, bases=bases):
            return bases[r // 8 % 2] + 1152 * (r // 16 * 8 + r % 8) + 144 * k

        for pattern in ([4] * 5, [4] * 4, [16], [8]):
            q = header = 0
            for k, warp in itertools.product(range(8), repeat=2):
                threads = range(32 * warp, 32 * warp + 32)
                for step in range(4):
                    q += len(
                        {
                            (address(t // 8 + 32 * step, k) + 16 + 16 * (t % 8)) // 32
                            for t in threads
                        }
                    )
                for width in pattern:
                    sectors = set()
                    for t in threads:
                        first = address(t // 2, k) + (t % 2) * 8 * (width == 8)
                        sectors.update((first + j) // 32 for j in range(width))
                    header += len(sectors)
            cost = plan.requests(pattern)
            assert q == 8 * cost["coeff_async_sector_references_mean"]
            assert header == 8 * cost["header_sector_references"]
            assert header + q == 8 * cost["combined_sector_references_mean"]
            assert cost["header_unique_sectors"] == 128
            assert cost["header_unique_bytes"] == 2048


def test_never_lower_untrusted_source_text_or_invalid_word_read():
    with pytest.raises(ValueError):
        lowering.name('wide"\n#error bad')
    with pytest.raises(ValueError):
        lowering.expression([(4, 0, 1)], [0, 1, 2, 3])
    for shift in (-32, 32):
        with pytest.raises(ValueError):
            lowering.expression([(1, shift, 1)], [0, 1, 2, 3])


def test_unknown_load_or_change_to_an_upper_output_register_is_terminal():
    from lab.portable_gpu import dream_header294 as proof

    for widths in ([4], [16, 8], [4.0] * 4, [8] * 2):
        with pytest.raises(ValueError):
            plan.requests(widths)
    # A vector load kills every destination even if its first register
    # never appears among the four accumulator inputs.
    fmas = [
        ("", proof.m.FUSED, ["R31", "R33", "R34", f"R{n}"]) for n in (9, 10, 11, 12)
    ]
    assert proof.carried(fmas) == ["R9", "R10", "R11", "R12"]
    with pytest.raises(ValueError, match="clobbered"):
        proof.carried([("", "LDG.E.128", ["R8", "[R4.64]"]), *fmas])
