"""Model-free schedule and receipt checks. The simulated compact output is request-specific."""
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from ironmule import ggml_binary, ggml_engine
from ironmule._experience_store import encode
from ironmule.ggml_batch import PromptBatch, _Layout
from lab.portable_gpu import handoff_probe as probe
from lab.portable_gpu import strategy_probe
from tests.engine.test_load_bins import _clean
from tests.engine.test_load_bins import trial as streams  # noqa: F401


def _encode(text, **_):
    specimen = text.split()[2].split("-")
    return [100 * int(specimen[0]) + int(specimen[1])] * 180


@pytest.fixture
def worker(streams, monkeypatch):  # noqa: F811
    engine, calls = streams
    monkeypatch.delenv("IRONMULE_MOE_BINS")
    header = "3" * 64
    for flag, value in (("TRACE", "1"), ("HANDOFF", probe.VERSION), ("BURST", "1"), ("GATHER", "0"),
                        ("ORDERED", "0"), ("STAGGER", "7"), ("HEADER", header)):
        monkeypatch.setenv("IRONMULE_MOE_" + flag, value)
    monkeypatch.setenv("IRONMULE_ARGMAX", "1")
    engine._moe_bins = False
    engine._moe_burst = True
    engine._moe_handoff = ggml_engine._handoff_trial()
    native = {"backend/CUDA": "7" * 64}
    monkeypatch.setattr(ggml_binary, "identity", lambda: {"sha256": native})

    def counter():
        return 39 * sum(len(call) > 16 for call in calls)

    tok = SimpleNamespace(encode=_encode)
    probe.suspend(engine)
    mixed = strategy_probe._mixed_panel(engine, ggml_engine.Job, tok, True, (0, 0), split_hashes=True,
                                       short_counter=counter, stagger=7)
    assert not engine.moe_handoff_events and mixed["stagger"]["pairs"] == 5
    return engine, tok, counter, {"mixed": mixed, "execution": {"native": native, "header": header}}


@pytest.mark.parametrize("packed", [False, True])
def test_full_frozen_output_and_exact_handoff_schedule(worker, packed):
    engine, tok, counter, confirmation = worker
    if packed:
        engine._moe_prompt_batch = PromptBatch.create(_Layout, engine.batch_cap)
    pristine = deepcopy(confirmation)
    proof = probe.run(engine, ggml_engine.Job, tok, counter, confirmation)
    assert not engine._moe_handoff and confirmation == pristine
    assert [p["counts"] for p in proof["panels"]] == [[1, 2, 1, 14, 16], [1, 7, 2, 9, 16]]
    assert [p["pairs"] for p in proof["panels"]] == [5, 6]
    assert [p["rows"] for p in proof["panels"]] == [394, 456]
    assert [p["short_calls"] for p in proof["panels"]] == [429, 390]
    for panel in proof["panels"]:
        assert len({tuple(tokens) for tokens, _ in panel["outputs"]}) == 16
    _clean(engine)
    probe.verify(json.loads(encode(proof)), pristine)
    with pytest.raises(ValueError):
        probe.run(engine, ggml_engine.Job, tok, counter, confirmation)


@pytest.mark.parametrize("edit", ["swapped", "reason", "fallback", "slot", "launch", "delta", "counts", "token",
                                  "missing", "extra", "type", "binding", "inferred", "timing"])
def test_failed_replay_is_never_an_activation(worker, edit):
    engine, tok, counter, confirmation = worker
    proof = probe.run(engine, ggml_engine.Job, tok, counter, confirmation)
    row = proof["panels"][-1]
    if edit == "swapped":
        row["outputs"][:2] = row["outputs"][1::-1]
    elif edit == "reason":
        row["outputs"][0][1] = "eos"
    elif edit == "fallback":
        row["fallback"] = 1
    elif edit == "slot":
        row["event"]["slots"].reverse()
    elif edit == "launch":
        row["short_calls"] -= 1
    elif edit == "delta":
        row["compact"] -= 1
    elif edit == "counts":
        row["counts"][0] = True
    elif edit == "token":
        row["outputs"][0][0][0] += 1
    elif edit == "missing":
        proof["panels"].pop()
    elif edit == "extra":
        proof["panels"].append(row)
    elif edit == "type":
        row["pairs"] = 6.
    elif edit == "binding":
        confirmation["execution"]["native"]["backend/CUDA"] = "8" * 64
    elif edit == "inferred":
        row["event"] = None
    else:
        row["elapsed"] = 0
    with pytest.raises(ValueError):
        probe.verify(proof, confirmation)


@pytest.mark.parametrize("fault", ["wrong-answer", "wrong-header", "late-load", "inactive", "fallback", "shape"])
def test_failed_direct_probe_does_not_leave_handoff_active(worker, monkeypatch, fault):
    engine, tok, counter, confirmation = worker
    if fault == "wrong-answer":
        confirmation["mixed"]["split_digests"][0] = "9" * 64
    elif fault == "wrong-header":
        monkeypatch.setenv("IRONMULE_MOE_HEADER", "4" * 64)
    elif fault == "late-load":
        identity = iter((confirmation["execution"]["native"], {"backend/CUDA": "1" * 64}))
        monkeypatch.setattr(ggml_binary, "identity", lambda: {"sha256": next(identity)})
    elif fault == "inactive":
        monkeypatch.setattr(engine, "_handoff_start", lambda *_: [])
    elif fault == "fallback":
        original = engine.run

        def run(*a, **k):
            served = original(*a, **k)
            engine.full_fallback_rows += 1
            return served

        monkeypatch.setattr(engine, "run", run)
    elif fault == "shape":
        monkeypatch.setattr(strategy_probe, "_INTERLEAVE", tuple(range(16)))
    with pytest.raises((ValueError, RuntimeError)):
        probe.run(engine, ggml_engine.Job, tok, counter, confirmation)
    assert not engine._moe_handoff
    _clean(engine)


def test_private_worker_emits_supplement_after_unmodified_base_sample(streams, monkeypatch, tmp_path):  # noqa: F811
    """Exercise the actual worker entry point with a local split-KV scheduler."""
    from ironmule import gguf_tokenizer, layout_codegen, mixed_policy
    from ironmule_product import ggml_bridge

    engine, calls = streams
    engine._moe_bins = False
    engine._moe_burst = True
    engine._moe_handoff = True
    engine.settings["flash_attn"] = True
    engine.close = lambda: None
    monkeypatch.delenv("IRONMULE_MOE_BINS")
    monkeypatch.delenv("IRONMULE_MOE_LEAD")
    monkeypatch.delenv("IRONMULE_MOE_SHORT")
    bits = (0, 1, 2)
    header = layout_codegen.DUAL_DIGESTS[bits, bits]
    flags = {"TRACE": "1", "HANDOFF": probe.VERSION, "BURST": "1", "GATHER": "0", "ORDERED": "0",
             "STAGGER": "7", "HEADER": header, "SHORT_BITS": json.dumps(bits), "MIXED": mixed_policy.VERSION,
             "LEAD_PROTOCOL": mixed_policy.SPLIT, "STRIPE": "0", "ROWS": "2", "STRIPE_2": "0", "STRIPE_4": "16",
             "STRIPE_8": "16", "STRIPE_MAP": "[0,16,16]"}
    for key, value in flags.items():
        monkeypatch.setenv("IRONMULE_MOE_" + key, value)
    for key in ("GGML_REDUCTION_TRIAL", "GGML_PREFILL_BATCH", "ARGMAX", "GGML_PACK"):
        monkeypatch.setenv("IRONMULE_" + key, "0")
    tokenizer = SimpleNamespace(encode=lambda text, **kw: _encode(text.replace("-1-", "00-")), close=lambda: None)
    monkeypatch.setattr(ggml_engine, "GgmlEngine", lambda *a, **k: engine)
    monkeypatch.setattr(gguf_tokenizer, "GgufTokenizer", lambda model: tokenizer)
    monkeypatch.setattr(ggml_binary, "identity", lambda: {"sha256": {"backend/CUDA": "7" * 64}})
    monkeypatch.setattr(ggml_bridge, "_layout_counter", lambda *a: lambda: 39 * sum(len(r) == 298 for r in calls))
    monkeypatch.setattr(ggml_bridge, "_short_counter", lambda *a: lambda: 39 * sum(16 < len(r) < 112 for r in calls))
    monkeypatch.setattr(ggml_bridge, "_stripe_counter", lambda *a: lambda: [0] * 9)
    wrapper = json.loads(encode(strategy_probe.probe(tmp_path)))
    assert set(wrapper) == {"sample", "handoff"}
    control = wrapper["sample"]
    assert control["pairs"] == 42 and control["compact"] == 1104 and control["fallback"] == 0
    assert control["mixed"]["stagger"]["pairs"] == 5 and "handoff" not in control
    assert wrapper["handoff"]["panels"][1]["pairs"] == 6
    probe.verify(wrapper["handoff"], control)
    _clean(engine)


def test_receipt_rejects_relabelled_treatment_as_control(worker):
    from ironmule._experience_store import sha

    engine, tok, counter, confirmation = worker
    proof = probe.run(engine, ggml_engine.Job, tok, counter, confirmation)
    original = confirmation["mixed"]["stagger"]
    original.update(pairs=6, short_calls=390)
    proof["confirmation_sha256"] = sha(encode(confirmation))
    with pytest.raises(ValueError):
        probe.verify(proof, confirmation)


def test_partial_first_token_exit_cannot_also_have_a_full_joint_decode(worker):
    from ironmule._experience_store import sha

    engine, tok, counter, confirmation = worker
    proof = probe.run(engine, ggml_engine.Job, tok, counter, confirmation)
    row = proof["panels"][0]
    row["outputs"][5] = [[3], "eos"]
    row["compact"] -= 11
    confirmation["mixed"]["split_digests"][0] = sha(encode(row["outputs"]))
    proof["confirmation_sha256"] = sha(encode(confirmation))
    with pytest.raises(ValueError):
        probe.verify(proof, confirmation)
