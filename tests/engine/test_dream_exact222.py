"""Regression probes for synthesis, layout, rounding boundaries and false passes."""

from dataclasses import replace
from struct import unpack_from

import pytest

from lab.portable_gpu import dream_exact222 as synth
from lab.portable_gpu import dream_exact223 as fixture
from lab.portable_gpu import dream_exact224 as judge
from lab.portable_gpu import dream_exact224_support as support
from lab.portable_gpu import dream_exact224_terms as terms


@pytest.fixture(scope="module")
def witness():
    lines = []
    for panel in range(4):
        for slot, case in enumerate(((0, 1, 2, 3), (2, 3, 1, 0))[panel % 2]):
            a = "3ec00000" if case == 1 else "3e99999a"
            b = a if case else "3e999993"
            lines.append(
                f"R {panel // 2} {panel % 2} {slot} {case}" + f" {a} {b} {a}" * 256
            )
    return fixture.old.audit(("\n".join(lines) + "\n").encode())


def test_constraint_coverage_and_redundancy_are_distinct(witness):
    raw, report = synth.generate(witness)
    assert len(report["eliminated"]) == 63
    sensitivity = support.contribution(report, witness)
    assert sensitivity["eliminated_alone"] == {
        "observed": 48,
        "block_order": 32,
        "fused": 48,
        "convert": 26,
        "minimum": 32,
    }
    assert sensitivity["remaining_without"] == {
        "observed": 1,
        "block_order": 1,
        "fused": 3,
        "convert": 2,
        "minimum": 2,
    }
    assert sensitivity["minimal_sets"] == [["fused", "convert", "minimum"]]
    assert len(sensitivity["subsets"]) == 32
    assert not sensitivity["drop_checks"] and not sensitivity["search_superiority"]
    # Recompute every subset from the scalar rules, independent of stored rejection reasons.
    examples = synth.specs(witness)
    codes = [rule for rule, _ in report["eliminated"]] + [
        tuple(report["rules"].values())
    ]
    for row in sensitivity["subsets"]:
        passed = sum(
            all(
                synth.simulate(code, examples[k][0]) == examples[k][1]
                for k in row["constraints"]
            )
            for code in codes
        )
        assert passed == row["consistent"]
    with pytest.raises(ValueError, match="incomplete"):
        support.contribution(
            {
                **report,
                "eliminated": report["eliminated"][1:] + [report["eliminated"][1]],
            },
            witness,
        )
    assert tuple(report["rules"].values()) == (256, False, True, True, True)
    inner = raw.split(b"static int repair(", 1)[1].split(b"static void read_exact", 1)[
        0
    ]
    assert b"ggml_" not in inner and inner.count(b"_mm256_maddubs_epi16") == 8
    assert inner.count(b"_mm256_fmadd_ps") == 2
    assert report["bounds"] == {
        "partial_bound": 15360,
        "main_bound": 30965760,
        "minimum_bound": 2064384,
    }
    with pytest.raises(ValueError, match="foreign witness"):
        synth.generate({**witness, "bit_identical": True})


def test_ambiguous_search_stops_instead_of_choosing_first(monkeypatch):
    monkeypatch.setattr(synth, "specs", lambda _: {})
    with pytest.raises(ValueError, match="ambiguous"):
        synth.infer({})


def test_signed_overflow_bound_applies_to_partial_sums():
    assert synth.reduce_products([("a", 1), ("b", 32766)])[1] == 32767
    with pytest.raises(ValueError, match="partial overflow"):
        synth.reduce_products([("a", 16384), ("b", 16384)])
    with pytest.raises(ValueError, match="leaf overflow"):
        synth.reduce_products([("a", 32768)])


@pytest.mark.parametrize(
    "kind,bits",
    [
        ("fma", ("32000000", "b2000000", "32800000", "00000000")),
        ("order", ("00000000",) * 4),
        ("convert", ("00000000", "00000000", "cbec4000", "00000000")),
        ("minimum", ("00000000",) * 4),
    ],
)
def test_known_scalar_results(kind, bits):
    case = fixture.directed(kind)
    assert tuple(judge.oracle(case.weights[0], x) for x in case.rows) == bits
    if kind == "convert":
        assert judge.charge(case.weights[0][1], case.rows[0][1]) == (30722895, 0)
        assert judge.charge(case.weights[0][1], case.rows[2][1]) == (-30965760, 0)


def test_minimum_and_dot_interventions_are_distinct():
    y = fixture.replay(0, 0).rows[0]
    w = fixture.constant()
    minimum = fixture.constant(0, 1)
    one = terms.crossed((w,) * 8, y)
    other = terms.crossed((minimum,) * 8, y)
    assert one == ["3e999993", "3e999993", "3e99999a", "3e99999a"]
    assert other == ["be999993", "be99999a", "be999993", "be99999a"]


def test_extreme_channel_scales_and_logical_interleave():
    columns = fixture.blind("a1" * 32, 0).weights
    packed = fixture.tile([w[0] for w in columns])
    for c, (w,) in enumerate(columns):
        assert unpack_from("<e", packed, c * 2)[0] == w.d
        assert unpack_from("<e", packed, 16 + c * 2)[0] == w.dmin
        for g in range(8):
            base = 32 + g * 12
            lower = packed[base + c % 4]
            middle = packed[base + c % 4 + 4]
            high = packed[base + c % 4 + 8]
            if c < 4:
                assert (w.scale[g], w.minimum[g]) == (lower & 63, middle & 63)
            else:
                assert w.scale[g] == (lower >> 6) * 16 + high % 16
                assert w.minimum[g] == (middle >> 6) * 16 + high // 16
        for i, v in enumerate(w.q):
            idx = 128 + 256 * (i // 64) + 64 * ((i % 32) // 8) + 8 * c + i % 8
            assert v == (packed[idx] >> (4 * ((i // 32) % 2))) & 15


def test_channel_domain_and_tail_bytes_checked_before_launch():
    t = fixture.blind("57" * 32, 0)
    row = t.rows[0][0]
    raw = fixture.payload(t, 0)
    assert len(raw) == 24 + 1152 + 2336
    assert not any(raw[-7 * 292 :])
    assert unpack_from("<16h", raw, 24 + 1152 + 4 + 256) == tuple(
        sum(row.q[j : j + 16]) for j in range(0, 256, 16)
    )
    with pytest.raises(ValueError, match="Q8_K"):
        fixture.payload(replace(t, rows=((replace(row, q=(128,) * 256),),)), 0)
    with pytest.raises(ValueError, match="Q4_K"):
        fixture.tile([replace(fixture.constant(), minimum=b"\x40" * 8)] * 8)
    with pytest.raises(ValueError, match="shape"):
        fixture.payload(replace(t, weights=t.weights[:-1]), 0)


def test_linked_binary_keys_a_fixed_shape_set():
    keys = ["00" * 32, "ff" * 32]
    for i in range(20):
        x, y = (fixture.blind(k, i) for k in keys)
        assert x.header(i) == y.header(i)
        assert x.rows != y.rows and x.weights != y.weights
        assert x == fixture.blind(keys[0], i)
    with pytest.raises(ValueError, match="holdout"):
        fixture.blind(keys[0], 20)


def demo():
    case = fixture.directed("order")
    data = ["P 0 4 16 3 1 1 24"]
    for i in range(4):
        data.append(f"R {i}" + " 00000000" * 64)
    return case, ("\n".join([*data, "OK 1", ""])).encode()


@pytest.mark.parametrize("path", range(4))
def test_distinguish_bad_controls_failed_repair_and_counterfactual(witness, path):
    case, data = demo()
    words = data.splitlines()
    fields = words[4].split()
    fields[2 + 15 * 4 + path] = b"80000000"
    words[4] = b" ".join(fields)
    bad = b"\n".join(words) + b"\n"
    if path in (0, 2):
        with pytest.raises(ValueError, match="reference"):
            judge.compare(bad, [case], witness)
    else:
        (report,) = judge.compare(bad, [case], witness)
        assert report["failures"] == (
            [[3, 15, "00000000", "80000000"]] if path == 1 else []
        )
        assert report["original_disagreements"] == int(path == 3)


def test_corrupt_rows_counters_nonfinite_and_stale_crossed_replay(witness):
    case, data = demo()
    for bad in (
        data[:-1],
        data.replace(b" 24\n", b" 23\n"),
        data.replace(b"R 3", b"R 1"),
        data.replace(b"00000000", b"7fc00000", 1),
        data + data,
    ):
        with pytest.raises(ValueError):
            judge.compare(bad, [case], witness)
    reports = judge.compare(data, [case], witness)
    with pytest.raises(ValueError, match="unbound"):
        terms.explain(data.replace(b"0000", b"0001", 1), [case], witness, reports)
