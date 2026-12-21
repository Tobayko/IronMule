"""Bind captured shared memory to the selected dual-slab CUDA header."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from ironmule import layout_codegen
from ironmule._experience_store import sha
from lab.portable_gpu import layout_check, layout_lab, layout_oracle, short_oracle

LONG = (0, 1, 2)
SHORT = (0, 1, 4)
OUTPUTS = {"host.f32": "a" * 64, "device.f32": "b" * 64}


def periods(*, short, dual):
    controls = (318, 8, 40992) if short else (405, 8, 42048)
    candidate = (2560, 1, 43040 if dual else 40992) if short else (3240, 1, 45120 if dual else 42048)
    counter = "short_counts" if short else "layout_counts"
    result = []
    for order in layout_oracle.ORDERS:
        arms = []
        for name in order:
            x, y, shared = candidate if name == "B" else controls
            timings = [{"launch": [x, y, 1, 32, 8, 1, shared], "us": [1.0] * layout_oracle.REPEATS}
                       for _ in range(3)]
            arm = {"name": name, "outputs": OUTPUTS, "timings": timings}
            if name == "B":
                arm[counter] = [[n, n + 1, n + 1, n + 9, n + 50] for n in (0, 50, 100)]
            arms.append(arm)
        result.append(arms)
    return result


def evidence(*, dual):
    layout = {"bits": list(LONG), "short_bits": list(SHORT), "parent": "c" * 64, "routing": "d" * 64,
                  "sha256": layout_codegen.digest(LONG, short_bits=SHORT, dual=dual)}
    if dual:
        layout["dual"] = True
    inputs = {"protocol": layout_lab.SERVICE, "layout": layout, "short": {}}
    build = {"nvcc": "12.8.93", "binaries": {"stock": "e" * 64, "candidate": "f" * 64}}
    hardware = {"cc": "8.6", "gpu": "synthetic", "driver": "fixture", "vram_mib": 48000, "device_sha256": "0" * 64}
    result = {"hardware": hardware, "build": build, "periods": periods(short=False, dual=dual),
                  "short": {"build": build, "periods": periods(short=True, dual=dual)}}
    return inputs, result


def test_dual_and_legacy_receipts_use_the_same_outputs_and_summary():
    inputs, result = evidence(dual=True)
    legacy_inputs, legacy_result = evidence(dual=False)
    summary = layout_check._receipt(inputs, result, OUTPUTS)
    assert summary == layout_check._receipt(legacy_inputs, legacy_result, OUTPUTS)
    assert summary["device_evaluated"] and summary["short"]["device_evaluated"]
    assert summary["layout_launches_per_candidate"] == summary["short"]["short_launches_per_candidate"] == 150
    with pytest.raises(ValueError, match="captured launch"):
        layout_check._receipt(legacy_inputs, result, OUTPUTS)


@pytest.mark.parametrize("short,name", [(False, "B"), (False, "A"), (True, "B"), (True, "AA")])
def test_dual_requires_specialized_sizes_only_on_candidate(short, name):
    inputs, result = evidence(dual=True)
    arms = (result["short"] if short else result)["periods"][-1]
    arm = next(row for row in arms if row["name"] == name)
    stock, specialized = (40992, 43040) if short else (42048, 45120)
    arm["timings"][-1]["launch"][-1] = stock if name == "B" else specialized
    with pytest.raises(ValueError, match="captured.*launch"):
        layout_check._receipt(inputs, result, OUTPUTS)


def test_dual_is_bound_to_a_short_header_and_keeps_generic_worker_checks():
    layout = evidence(dual=True)[0]["layout"]
    missing = {key: value for key, value in layout.items() if key != "short_bits"}
    with pytest.raises(ValueError, match="both routed layouts"):
        layout_check._inputs(missing, None)
    wrong_header = deepcopy(layout)
    wrong_header["sha256"] = layout_codegen.digest(LONG, short_bits=SHORT)
    with pytest.raises(ValueError, match="unbound dual MMQ header"):
        layout_check._inputs(wrong_header, None)
    workers = layout_lab._service_workers()
    assert all(b"mmq_get_nbytes_shared(cfg, 860) == 42048" in source for source in workers.values())
    assert all(b"mmq_get_nbytes_shared(cfg, 860) == 40992" in source
               for source in short_oracle.workers(workers).values())


def test_prepare_binds_dual_header_and_both_isolated_launches(monkeypatch):
    inputs, result = evidence(dual=True)
    layout, candidate = inputs["layout"], b"synthetic candidate"
    layout["sha256"] = sha(candidate)
    calls = []

    def generate(stock, bits, *, short_bits, dual):
        assert (stock, bits, short_bits, dual) == (b"stock", LONG, SHORT, True)
        calls.append("header")
        return candidate

    def dispatch(header, bits, dual, *, short):
        assert header == candidate and bits == (SHORT if short else LONG) and dual is True
        calls.append("short" if short else "long")
        blobs = {name: name.encode() for name in OUTPUTS}
        reading = result["short"] if short else {k: v for k, v in result.items() if k != "short"}
        for period in reading["periods"]:
            for arm in period:
                arm["outputs"] = {name: sha(blob) for name, blob in blobs.items()}
        return reading, blobs

    def regular(_work, _tables, _headers, header, _workers, device, bits, *, instrumented, dual):
        assert device and instrumented
        return dispatch(header, bits, dual, short=False)

    def short(_work, _headers, header, _workers, hardware, bits, *, dual):
        assert hardware == result["hardware"]
        return dispatch(header, bits, dual, short=True)

    def summary(info, _tables, readings, blobs):
        return layout_check._receipt(info, readings, {name: sha(blob) for name, blob in blobs.items()})

    monkeypatch.setattr(layout_check.layout_policy, "select", lambda *_, **kw: layout)
    monkeypatch.setattr(layout_lab, "_headers", lambda *_: {layout_lab.TARGET: b"stock"})
    monkeypatch.setattr(layout_codegen, "digest", lambda *_, **kw: sha(candidate))
    monkeypatch.setattr(layout_codegen, "generate", generate)
    monkeypatch.setattr(layout_oracle, "cases", lambda *_: ([], SimpleNamespace(tobytes=lambda: b"fixture")))
    monkeypatch.setattr(layout_lab, "_experiment", regular)
    monkeypatch.setattr(short_oracle, "experiment", short)
    monkeypatch.setattr(layout_check, "_summary", summary)
    memory = SimpleNamespace(entries=lambda **kw: [], append=lambda *a, **kw: "fixture")
    receipt = layout_check.prepare(memory, None, {"hardware": result["hardware"]}, layout["parent"], {})()
    assert calls == ["header", "long", "short"]
    assert receipt["inputs"]["layout"]["dual"] is True
