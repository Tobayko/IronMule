"""A change in resident weight groups must never survive as one implementation."""

import time
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import pytest

from ironmule import w4_memory
from ironmule_product import compare, compare_servers, compare_tokenizer
from lab.portable_gpu import (
    paired_audit,
    paired_drift,
    paired_memory,
    production_compare,
)


def test_replay_the_six_actual_a40_starts_and_preserve_every_rejected_cell(monkeypatch):
    monkeypatch.delenv("IRONMULE_W4_MEMORY", raising=False)
    archive = paired_drift.read()
    result = paired_drift.verify(archive)
    assert result["admission"] is result["g2"] is result["allow_comparison"] is False
    observed = result["observed"]
    assert set(observed) == {"awq", "gguf"} and observed["awq"] == observed["gguf"]
    assert [r["copies"] for r in observed["gguf"]] == [
        9332326400,
        8219934720,
        8219934720,
    ]
    assert [r["shapes"] for r in observed["gguf"]] == [5, 4, 4]
    assert result["proposed_only"] == {
        "ceiling": 42 << 30,
        "copies": 7139901440,
        "table": "98a477fa9df63b5044419641b5ed5e274174c3dcd42c4771bf2a72130ff14a7b",
    }
    # The independent gate must still reject the unmodified study.
    for t in archive["observations"].values():
        with pytest.raises(ValueError, match="mixed runtime"):
            paired_audit.audit(t)
    archive["observations"]["awq"]["measurements"].pop()
    with pytest.raises(ValueError, match="missing or reordered"):
        paired_drift.verify(archive)


def _simulated():
    doc = paired_drift.read()
    original = doc["observations"]["gguf"]["arms"][0]["identity"]
    calibration = doc["calibration"]
    model, table = paired_memory.table(calibration)
    plan = paired_drift.planned(model, table, original["w4_memory"]["proposed"])
    original["ggml"]["w4_table_sha256"] = plan.record["selection_sha256"]
    original["w4_memory"].update(
        proposed={k: plan.record[k] for k in paired_memory.EXPOSED},
        repacked_bytes_at_start=plan.repack,
        capacity={
            "policy": "repeatable",
            "observed_bucket": 44 << 30,
            "ceiling": 42 << 30,
        },
    )
    return original, (calibration, model, table)


def test_timing_never_relies_on_missing_or_changed_resident_bytes(monkeypatch):
    monkeypatch.setenv("IRONMULE_W4_MEMORY", "repeatable")
    a, inputs = _simulated()
    b = deepcopy(a)
    b["w4_memory"]["capacity"]["observed_bucket"] = 43 << 30
    arms = [{"identity": s} for s in (a, b)]
    compare.check_restarts(arms)
    assert paired_memory._arm(*inputs, a) == paired_memory._arm(*inputs, b)
    for section, field, invalid in (
        ("capacity", "ceiling", 41 << 30),
        ("capacity", "policy", "auto"),
        ("capacity", "observed_bucket", (42 << 30) - 1),
        ("capacity", "observed_bucket", (42 << 30) + 1),
        ("capacity", "observed_bucket", 45 << 30),
        ("proposed", "total", 43 << 30),
        ("proposed", "free_bucket", 43 << 30),
        ("w4_memory", "repacked_bytes_at_start", None),
        ("w4_memory", "repacked_bytes_at_start", 1),
        ("ggml", "kg_sha256", "c" * 64),
        ("ggml", "w4_table_sha256", "a" * 64),
    ):
        changed = deepcopy(b)
        memory = changed["w4_memory"]
        (changed if section in changed else memory)[section][field] = invalid
        with pytest.raises(compare.Unverified):
            compare.check_restarts([arms[0], {"identity": changed}])
        with pytest.raises(ValueError):
            paired_memory._arm(*inputs, changed)
    del b["w4_memory"]["capacity"]
    with pytest.raises(compare.Unverified):
        compare.check_restarts(arms)


@pytest.mark.parametrize("native", [False, True])
def test_abort_after_warmup_before_any_timing_if_the_w4_table_changed(
    monkeypatch, native
):
    # Replay the two different launches without opening a socket or inspecting rates.
    monkeypatch.delenv("IRONMULE_W4_MEMORY", raising=False)
    t = paired_drift.read()["observations"]["awq" if native else "gguf"]
    key = "deployments" if native else "arms"
    first, second = [a for a in t[key] if a["identity"]["engine"] == "ironmule"][:2]
    # Even if the reported host binding neglected to include the new table.
    current = second["identity"]
    current["ggml"]["machine"] = first["identity"]["ggml"]["machine"]
    report = {key: [first], "protocol": {}, "current": {}, "failures": []}
    args = SimpleNamespace(
        gguf_sha256=current["gguf_sha256"],
        tokenizer_sha256=current["tokenizer_sha256"],
        seed=17,
        repeats=1,
        engines=["ironmule"],
        max_tokens=8,
        stop_on_failure=True,
    )
    monkeypatch.setattr(compare_servers, "open_server", lambda *a: nullcontext(current))
    monkeypatch.setattr(compare_servers, "prepare_artifacts", lambda *a: None)
    monkeypatch.setattr(compare_servers, "refresh_identity", lambda *a: None)
    monkeypatch.setattr(
        compare_tokenizer,
        "preflight",
        lambda *a: {"verified": True, "prompt_tokens": [4]},
    )
    data = {1: (["prompt"], [])}
    monkeypatch.setattr(compare, "workloads", lambda *a: data)
    monkeypatch.setattr(compare, "stream", lambda *a, **kw: {"prompt_tokens": 4})
    monkeypatch.setattr(
        compare, "batch", lambda *a, **kw: pytest.fail("reached timed traffic")
    )

    def save(stage):
        report["stage"] = stage

    with pytest.raises(compare.Unverified, match="changed at restart"):
        if native:
            production_compare.measure(
                args, "ironmule_gguf", 1, data, report, save, time.monotonic() + 15
            )
        else:
            compare.run(args, report, save, time.monotonic() + 15)
    assert report["stage"] == "warmup" and len(report[key]) == 2


def test_hold_capacity_across_unseen_memory_sizes_or_refuse_to_run():
    for gib in (16, 24, 31, 44, 47, 63, 79, 96):
        total = (gib << 30) + 183227
        cap = (gib - 2) << 30
        for free in (cap, cap + 1, cap + (1 << 30), total - 1, total):
            assert w4_memory.repeatable_capacity(free, total) == cap
        for free in (cap - 1, 0, False, total + 1, float(total)):
            with pytest.raises(ValueError):
                w4_memory.repeatable_capacity(free, total)
