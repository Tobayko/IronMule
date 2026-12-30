"""Separate packed storage, logical work and unobserved physical traffic."""

from dataclasses import replace
from random import Random

import pytest

from ironmule.performance_architecture import price
from ironmule.performance_work import Batch
from lab.portable_gpu import dream_performance_qwen as q

SPEC = q.geometry(q.MODEL, "F16")
DEVICE = {"gpu": "NVIDIA RTX A6000", "device_sha256": "e" * 64}


def test_layer_local_routes_preserve_partial_identification_and_quantized_sizes():
    batch = Batch(q.MODEL, "0" * 64, ((1, 90, True), (1, 23, True)))
    common = (2,) * 8 + (0,) * 248
    separate = (1,) * 16 + (0,) * 240
    mixed = (common,) * 10 + (separate,) * 29 + (None,)
    info = SPEC.profile(batch, logit_rows=2, counts=mixed, unique_inputs=1)
    assert info["active_expert_layers"] == [552, 560]
    assert info["measured_layers"] == 39 and info["assignments"] == 640
    assert info["model_storage_bytes"] == 22_005_033_472
    up, down = (info["matrix"][name]["active_bytes"] for name, _ in SPEC.routed)
    assert up == [x * 2 * 512 * 8 * 144 for x in (552, 560)]
    assert down == [x * 2048 * 2 * 176 for x in (552, 560)]
    assert info["attention"]["write_bytes"] == 40960
    assert info["measured_dram_bytes"] is info["measured_vram_bytes"] is None
    diff = info["weight_bytes"][1] - info["weight_bytes"][0]
    assert diff == 8 * (2 * 512 * 8 * 144 + 2048 * 2 * 176)
    assert SPEC.profile(batch, logit_rows=2)["weight_bytes"][0] == 2_606_655_616
    for bad in [
        mixed[:-1],
        mixed[:-1] + ((1,) * 256,),
        mixed[:-1] + ((4,) * 4 + (0,) * 252,),
        mixed[:-1] + ((True,) * 16 + (0,) * 240,),
    ]:
        with pytest.raises(ValueError):
            SPEC.profile(batch, logit_rows=2, counts=bad)


def test_kv_capacity_cache_and_algorithm_repricing_never_suggest_saturation():
    batch = Batch(q.MODEL, "1" * 64, ((92, 100, False), (1, 456, True)))

    def show(spec, **kw):
        return price(
            spec,
            batch,
            device=DEVICE["device_sha256"],
            rates=q.nominal(DEVICE),
            logit_rows=2,
            capacity=spec.size() + 650 * 20480,
            **kw,
        )

    small = show(SPEC)
    wide = show(q.geometry(q.MODEL, "F32"))
    assert not small["profile"]["exceeds_capacity_without_offload"]
    assert wide["profile"]["exceeds_capacity_without_offload"]
    for i in range(2):
        cheap = show(SPEC, cache_hits=42000)["conditional_active_once"][i]
        regular = small["conditional_active_once"][i]
        more = wide["conditional_active_once"][i]
        assert cheap["demand"]["dram"] == regular["demand"]["dram"] - 42000
        assert more["demand"]["dram"] == regular["demand"]["dram"] + 649 * 20480
        for line in (cheap, regular, more):
            nominal = line["lines"]["nominal"]
            assert (
                nominal["status"] == "partial" and not nominal["evidence_for_proximity"]
            )
            assert not nominal["hardware_maximum"] and line["measured_gain"] is None
        assert (
            show(SPEC, cache_hits=None)["conditional_active_once"][i]["demand"]["dram"]
            is None
        )
    with pytest.raises(ValueError):
        show(SPEC, cache_hits=2**45)
    with pytest.raises(ValueError):
        show(replace(SPEC, model="7" * 64))


def test_coalesced_spans_equal_independent_per_token_replay_for_unseen_shapes():
    rng = Random(967913)
    cases = [((55, 6), (26, 3)), ((55, 1), (55, 1)), ((149, 120),) * 4]
    cases += [
        tuple((rng.randrange(1, 1827), rng.randrange(1, 9)) for _ in range(w))
        for w in (1, 2, 3, 7, 9, 13, 16)
    ]
    for lengths in cases:
        out = q.wave(SPEC, DEVICE, lengths)
        total = before = after = 0
        high = 0
        for t in range(max(m for p, m in lengths)):
            rows = tuple(
                (1, p + t - 1, True) if t else (p, 0, False)
                for p, m in lengths
                if m > t
            )
            batch = Batch(q.MODEL, "f" * 64, rows)
            profile = SPEC.profile(batch, logit_rows=len(rows))
            total += profile["logical_ops"]
            # Manual full attention layers: 2 heads x K and V x 256 x 2 bytes.
            kv = 10 * 2 * 2 * 256 * 2 * sum(n + prev for n, prev, _ in rows)
            high = max(high, kv)
            before += profile["weight_bytes"][0] + kv
            after += profile["weight_bytes"][1] + kv
        assert high == out["private_kv_high_bytes"]
        assert total == sum(s["logical_ops"] for s in out["phases"])
        assert [before, after] == [
            sum(s["cold_bytes"][i] for s in out["phases"]) for i in range(2)
        ]
        assert out["decode"] + len(lengths) == out["outputs"]
        if lengths == cases[0]:
            assert [(s["width"], s["steps"]) for s in out["phases"]] == [
                (2, 1),
                (2, 2),
                (1, 3),
            ]
    unpriced = q.wave(SPEC, {**DEVICE, "gpu": "unseen"}, ((13, 2),))
    assert all(r["dram_only_ns"] is None for r in unpriced["phases"])
    for shape in [(), ((True, 2),), ((1, False),), ((262144, 2),), ((7, 0),)]:
        with pytest.raises(ValueError):
            q.wave(SPEC, DEVICE, shape)
    with pytest.raises(ValueError):
        q.geometry("0" * 64, "F16")
