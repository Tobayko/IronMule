"""Fixture-only tests of the binding between tuning and served-memory evidence."""

from copy import deepcopy

import pytest

from ironmule import w4_memory
from lab.portable_gpu import paired_attempt
from lab.portable_gpu import paired_memory as check


def example():
    # The archived A40 trial did not produce any IronMule timing. The three
    # identical synthetic rounds exercise the validator only.
    old = paired_attempt.read("memory")
    fixture = old["calibration"]
    fixture.update(
        geometry=old["geometry"],
        rejected=[],
        rounds=[
            {**entry, "round": i} for entry in fixture["entries"] for i in range(3)
        ],
    )
    model, table = check.table(fixture)
    chosen = w4_memory.plan(
        model,
        table,
        free=44 << 30,
        total=46068 << 20,
        context=2048,
        width=8,
        physical=8192,
    )
    identity = {
        "engine": "ironmule",
        "device_name": fixture["device"],
        "serving_device": "gpu",
        "autonomous": True,
        "gguf_sha256": fixture["gguf"],
        "w4_memory": {
            "mode": "partial",
            "repacked_bytes_at_start": chosen.repack,
            "proposed": {k: chosen.record[k] for k in check.EXPOSED},
        },
        "ggml": {
            "kg_sha256": fixture["kernel"],
            "w4_table_sha256": chosen.record["selection_sha256"],
            "seqs": 16,
            "seq_ctx": 2048,
            "pack": True,
            "ubatch": chosen.physical,
            "kernel_mask": {"tokens_served": [1, 2], "q6k_tokens_served": []},
        },
    }
    return fixture, model, table, identity


def test_recalculate_served_table_then_detect_changed_call_path():
    c, model, table, arm = example()
    result = check._arm(c, model, table, arm)
    assert (
        result["forecast"] == result["copies_at_start"] < sum(model.budgets().values())
    )
    for k, value in (
        ("seqs", 32),
        ("ubatch", 8192),
        ("w4_table_sha256", c["table"]),
        ("kg_sha256", "a" * 64),
        ("kernel_mask", {"tokens_served": [9], "q6k_tokens_served": []}),
    ):
        changed = deepcopy(arm)
        changed["ggml"][k] = value
        with pytest.raises(ValueError):
            check._arm(c, model, table, changed)
    arm["w4_memory"]["repacked_bytes_at_start"] += 1
    with pytest.raises(ValueError):
        check._arm(c, model, table, arm)
    c["rounds"][-1]["rel_err"] = c["limit"] + 1e-8
    with pytest.raises(ValueError):
        check.table(c)


def test_stock_after_failed_gate_must_drop_both_library_and_observer():
    c, model, table, arm = example()
    arm["w4_memory"]["mode"] = "stock"
    with pytest.raises(ValueError):
        check._arm(c, model, table, arm)
    arm["ggml"].update(
        kg_sha256=None,
        w4_table_sha256=None,
        pack=False,
        kernel_mask={"tokens_served": None, "q6k_tokens_served": None},
    )
    with pytest.raises(ValueError):
        check._arm(c, model, table, arm)
    arm["w4_memory"]["repacked_bytes_at_start"] = None
    result = check._arm(c, model, table, arm)
    assert (
        result["mode"] == "stock"
        and result["forecast"] > 0
        and result["copies_at_start"] is None
    )
    arm["ggml"]["kernel_mask"] = {}
    with pytest.raises(ValueError, match="inconsistent dispatch"):
        check._arm(c, model, table, arm)


def test_a_matching_table_cannot_cover_up_an_omitted_calibration():
    # Removing a failed width would allow interpolation. Even a rehashed
    # table for the shorter report must be rejected.
    import hashlib

    from ironmule import w4_kernels

    c, _, _, _ = example()
    removed = c["entries"].pop(0)
    c["rounds"] = c["rounds"][3:]
    c["calibrated"] -= 1
    keys = ("type", "N", "K", "B")
    rejected = {key: removed[key] for key in keys}
    c["table"] = hashlib.sha256(w4_kernels.table_lines(c).encode()).hexdigest()
    with pytest.raises(ValueError, match="missing"):
        check.table(c)
    c["rejected"] = [list(rejected.values())]
    c["table"] = hashlib.sha256(
        w4_kernels.table_lines({**c, "measured": [rejected]}).encode()
    ).hexdigest()
    _, raw = check.table(c)
    assert not any(
        [int(col) for col in line.split()[:4]] == c["rejected"][0]
        for line in raw.splitlines()
    )
    c["rounds"][1]["copies"] += 1
    with pytest.raises(ValueError, match="between rounds"):
        check.table(c)
    c["rounds"][1]["copies"] -= 1
    c["entries"][0]["gb_s"] += 1
    with pytest.raises(ValueError, match="calibration costs"):
        check.table(c)
