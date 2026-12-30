"""Rejection boundaries for the live-Y receipt and the untimed two-call probe."""

from types import SimpleNamespace

import pytest
from test_short_wave_engine import streams, trial  # noqa: F401

from ironmule import ggml_binary
from ironmule._experience_store import encode, sha
from ironmule_product import ggml_bridge
from lab.portable_gpu import kernel_profile
from lab.portable_gpu import profile_live_recheck as review


def test_transfer_binds_distinct_study_device_and_anchors():
    data = dict(version=review.VERSION, **review.paired.DENY)
    data.update({field: sha(field.encode()) for field in review.FIELDS})
    raw = encode(data)
    card = {
        "gpu": "NVIDIA RTX A6000",
        "cc": "8.6",
        "cpu": "test",
        "driver": "test",
        "vram_mib": 46068,
        "device_sha256": data["device"],
    }
    hw = dict(arch="x86_64", **card)
    args = (data["study"], data["tip"], hw)
    assert review._read(raw, sha(raw), *args) == (data, card)
    for targets in (
        (data["tip"], data["study"], hw),
        (*args[:2], dict(hw, device_sha256="e" * 64)),
        (*args[:2], dict(hw, arch="arm64")),
    ):
        with pytest.raises(ValueError):
            review._read(raw, sha(raw), *targets)
    for tamper in (
        {"g2": True},
        {"serving_authorized": True},
        {"j16_challenge": data["j8_challenge"]},
        {"j8_receipt": "0" * 64},
        {"extra": 1},
    ):
        altered = encode(data | tamper)
        with pytest.raises(ValueError):
            review._read(altered, sha(altered), *args)
    with pytest.raises(ValueError):
        review._read(raw + b" ", sha(raw), *args)


@pytest.mark.parametrize(
    "fault",
    ["none", "control", "reversed", "missing", "wrong-image", "extra", "bad-answer"],
)
def test_probe_observes_each_synchronized_call(trial, monkeypatch, fault):  # noqa: F811
    engine, calls = trial
    engine._moe_burst = True
    engine.L.llama_cpp = SimpleNamespace(_lib=object())
    monkeypatch.setattr(engine, "_clear", lambda: None)
    expected = sha(b"frozen")

    def task(n):
        return SimpleNamespace(
            key=str(n),
            prompt=n,
            limit=1,
            grade=lambda x: x == [n + 1] and fault != "bad-answer",
        )

    monkeypatch.setattr(
        kernel_profile, "panel", lambda _: {"tail2": ([task(55), task(26)], None)}
    )
    tokenizer = SimpleNamespace(
        decode=list,
        apply_chat_template=lambda msg, **kw: [msg[0]["content"]] * msg[0]["content"],
    )
    monkeypatch.setattr(ggml_bridge, "_cuda_image", lambda _: (object(), True))
    monkeypatch.setattr(
        ggml_binary,
        "loaded_objects",
        lambda _: {"backend/CUDA": sha(b"bad") if fault == "wrong-image" else expected},
    )
    reads = []

    def snapshot(image, *, candidate):
        reads.append(True)
        if not candidate:
            return None
        rows = {str(n): 0 for n in review.mixed.panel.ROWS}
        for call in calls:
            size = len(call)
            if size in (52, 29):
                target = 81 - size if fault == "reversed" else size
                rows[str(target)] += 38 if size == 29 and fault == "missing" else 39
        if fault == "extra" and len(reads) == 4:
            rows["52"] += 39
        return {
            "rows": rows,
            "j8": sum(rows.values()),
            "j16": 0,
            "header": review.binding.HEADER,
            "panel": review.mixed.PIN,
        }

    monkeypatch.setattr(review.binding, "snapshot", snapshot)
    events = []
    prior = engine.observer = lambda *args: events.append(args)

    def run():
        return review.probe(
            engine, tokenizer, candidate=fault != "control", expected=expected
        )

    if fault in ("none", "control"):
        result = run()
        assert result["g2"] is result["serving_authorized"] is False
        assert len(result["answers"]) == 2 and all(
            len(h) == 64 for h in result["answers"]
        )
        assert "timings" not in result
        if fault == "none":
            assert [len(call) for call in calls] == [52, 29]
            assert [e[1] for e in events] == [52, 29]
            assert result["submissions"]["j8"] == 78
            with pytest.raises(ValueError, match="used probe"):
                run()
        else:
            assert "submissions" not in result
    else:
        with pytest.raises(ValueError):
            run()
    assert engine.observer is prior
