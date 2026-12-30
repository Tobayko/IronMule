"""Bound real byte counts, never infer an efficiency from a proxy or a foreign rate."""

from dataclasses import replace

import pytest

from ironmule import performance_work as shape
from ironmule import resource_roofline as r
from ironmule._experience_store import encode, sha

DEVICE = sha(b"device")
SCOPE = sha(b"workload")
ALGO = sha(b"algorithm")
PROBE = sha(b"protocol")


def _peak(resource, value):
    return r.Rate(
        DEVICE,
        resource,
        shape.OPS if resource == "compute" else "bytes",
        "nominal",
        value * r.NS,
        PROBE,
    )


def test_binding_rates_and_algorithm_specific_bottleneck_switch_without_summing():
    base = r.Demand(SCOPE, ALGO, "lower_bound", shape.OPS, 4800, 800, 400, 0, 10, 5)
    rates = (_peak("compute", 100), _peak("dram", 10), _peak("cache", 20))
    previous = r.assess(base, rates, device=DEVICE, elapsed_ns=100)
    line = previous["lines"]["nominal"]
    assert (
        line["practical_efficiency"] is None
        and line["estimated_floor_ns"] == 80
        and line["evidence_for_proximity"]
    )
    assert line["conditional_units_per_s"] == 62_500_000
    change = replace(base, algorithm=sha(b"less memory"), dram=320)
    new = r.assess(change, rates, device=DEVICE)
    result = r.compare(previous, new, kind="nominal")
    assert result["before"] == ["dram"] and result["after"] == ["compute"]
    assert (
        result["conditional_speedup"] == pytest.approx(80 / 48)
        and not result["approved"]
    )
    assert r.assess(replace(change, serial_ns=60), rates, device=DEVICE)["lines"][
        "nominal"
    ]["limiting"] == ["dependencies"]
    q = r.assess(base, rates, device=DEVICE, elapsed_ns=79)["lines"]["nominal"]
    assert (
        q["status"] == "inconsistent"
        and q["exceeds"] == ["dram"]
        and not q["evidence_for_proximity"]
    )
    for incomplete in (
        replace(base, cache=None),
        replace(base, serial_ns=None),
        replace(base, link=1),
    ):
        line = r.assess(incomplete, rates, device=DEVICE, elapsed_ns=100)["lines"][
            "nominal"
        ]
        assert line["status"] == "partial" and not line["evidence_for_proximity"]
    with pytest.raises(ValueError):
        r.assess(base, rates, device=sha(b"different"))
    with pytest.raises(ValueError):
        r.assess(base, rates + rates[:1], device=DEVICE)
    with pytest.raises(ValueError):
        r.assess(replace(base, arithmetic="other"), rates, device=DEVICE)
    with pytest.raises(ValueError):
        replace(base, basis="proxy")
    with pytest.raises(ValueError):
        replace(base, dram=False)


def test_disjoint_dynamic_calibration_updates_sustainable_comparator_only():
    rows = tuple(
        r.Sample(sha(encode(i)), DEVICE, PROBE, "dram", "bytes", n, 10, 10 + i)
        for i, n in enumerate((90, 260, 100, 50))
    )

    def fit(samples):
        return r.calibrate(
            samples, device=DEVICE, protocol=PROBE, now_ns=20, max_age_ns=10
        )

    rate = fit(rows[:3])
    assert (
        rate.per_s == 10 * r.NS
        and fit(rows).per_s == 9_500_000_000
        and fit(tuple(reversed(rows))) == fit(rows)
    )
    work = r.Demand(SCOPE, ALGO, "counter", shape.OPS, 0, 800, 0, 0, 0)
    valid = r.assess(work, (rate,), device=DEVICE, elapsed_ns=100)
    assert valid["lines"]["measured"]["practical_efficiency"] == 0.8
    for basis in ("lower_bound", "conditional"):
        assert (
            r.assess(
                replace(work, basis=basis), (rate,), device=DEVICE, elapsed_ns=100
            )["lines"]["measured"]["practical_efficiency"]
            is None
        )
    for patch in (
        {"device": PROBE},
        {"protocol": ALGO},
        {"at_ns": 9},
        {"at_ns": 20},
        {"run": rows[1].run},
        {"channel": "link"},
    ):
        with pytest.raises(ValueError):
            fit((replace(rows[0], **patch), *rows[1:]))
    with pytest.raises(ValueError):
        fit(rows[:2])
    with pytest.raises(ValueError):
        r.assess(work, (rate, _peak("dram", 8)), device=DEVICE)


def test_quantized_experts_account_for_repeated_routes_reuse_and_unknowns():
    batch = shape.Batch(DEVICE, SCOPE, ((55, 0, False), (55, 0, False)))
    p = shape.Projection(2048, 512, 2, "Q4_K", 256, 8)
    concentrated = p.profile(batch, (110,) * 8 + (0,) * 248)
    spread = p.profile(batch, (4,) * 220 + (0,) * 36)
    assert p.profile(batch)["active_weight_bytes"] is None
    assert p.profile(batch)["active_bytes_range"] == [8 * 1179648, 256 * 1179648]
    assert (
        concentrated["active_weight_bytes"] == 8 * 1179648
        and spread["active_weight_bytes"] == 220 * 1179648
    )
    assert spread["logical_ops"] == concentrated["logical_ops"] == 2 * 880 * 2048 * 1024
    assert p.profile(batch)["per_assignment_no_reuse_bytes"] == 880 * 1179648
    assert (
        shape.Projection(1024, 256, 1, "F16").profile(batch)["active_weight_bytes"]
        == 524288
    )
    for counts in (
        (110,) * 7 + (0,) * 249,
        (111, 109) + (110,) * 6 + (0,) * 248,
        (True,) * 256,
    ):
        with pytest.raises(ValueError):
            p.profile(batch, counts)
    with pytest.raises(ValueError):
        replace(p, depth=2047)


def test_kv_context_phase_and_unavailable_traffic():
    joint = shape.Batch(DEVICE, SCOPE, ((3, 4, False), (1, 8, True)))
    f = shape.Attention(2, 8, 2, 128, "F16", "Q8_0")
    out = f.profile(joint)
    row = 2 * 2 * (256 + 136)
    assert out["batch"]["phase"] == "joint" and out["attended_positions"] == 27
    assert out["prior_once_bytes"] == 12 * row and out["write_bytes"] == 4 * row
    assert out["per_query_read_bytes"] == 27 * row

    def load(**kw):
        fields = {
            "logical_ops": 32,
            "weight_reads": 100,
            "kv_read": 8,
            "kv_write": 3,
            "extra_bytes": 6,
            "cache_hits": 12,
            "cache_traffic": 200,
            "link": 0,
            "serial_ns": 0,
        }
        return shape.scenario(SCOPE, ALGO, **(fields | kw))

    assert load().dram == 105
    for k in ("kv_read", "kv_write", "extra_bytes", "weight_reads", "cache_hits"):
        assert load(**{k: None}).dram is None
    with pytest.raises(ValueError):
        load(cache_hits=109)
    with pytest.raises(ValueError):
        replace(joint, requests=((2, 0, True),))
