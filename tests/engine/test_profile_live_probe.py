"""CPU checks for disposable 55/26 preflight evidence. No hardware claims."""

import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ironmule import (
    arrival_policy,
    ggml_binary,
    ggml_engine,
    gguf_tokenizer,
    layout_policy,
    mixed_policy,
    ttft_policy,
    wave_policy,
)
from ironmule._experience_store import encode, sha
from lab.portable_gpu import (
    cuda_dream,
    generation_build,
    paired_watch,
    strategy_probe,
    strategy_search,
)
from lab.portable_gpu import profile_live_probe as probe


def _image(label):
    return {
        name: sha((name + label).encode()) for name in layout_policy.NATIVE.values()
    }


def _answers(role, expected):
    result = {
        "role": role,
        "binary": expected,
        "answers": [sha(b"55"), sha(b"26")],
        **probe.DENY,
    }
    if role == "control":
        return result
    snapshots = []
    rows = {str(n): 0 for n in probe.binding.panel.ROWS}
    for size in (None, 52, 29):
        if size:
            rows[str(size)] = 39
        snapshots.append(
            {
                "rows": dict(rows),
                "j8": sum(rows.values()),
                "j16": 0,
                "header": probe.binding.HEADER,
                "panel": probe.binding.PIN,
            }
        )
    return {
        **result,
        "snapshots": snapshots,
        "submissions": probe.binding.check_prefix(*snapshots),
    }


@pytest.fixture
def live(tmp_path, monkeypatch):
    device = sha(b"card")
    profile = {
        "profile_live": {
            "version": probe.review.VERSION,
            "study": sha(b"exp"),
            "tip": sha(b"tip"),
            "ticket": sha(b"ticket"),
        },
        "profile_mmq": {
            "version": "j8-j16-live-y-v1",
            "header": probe.binding.HEADER,
            "build": probe.binding.panel.BUILD,
            "panel": sha(b"j8"),
            "device": device,
        },
        "profile_pair": {"build": probe.review.paired.BUILD, "panel": sha(b"j16")},
        "short_wave": ttft_policy.SHORT_WAVE,
        "before_send": ttft_policy.BEFORE,
        "paired_prefix": ttft_policy.PREFIX,
    }
    champion = {
        "hardware": {
            "device_sha256": device,
            "gpu": "NVIDIA RTX A6000",
            "cc": "8.6",
            "arch": "x86_64",
        },
        "runtime": {
            **deepcopy(profile),
            "wave_policy": wave_policy.VERSION,
            "arrival_policy": arrival_policy.DRAIN,
            "mixed_policy": mixed_policy.VERSION,
            "mixed_decode": {"test": True},
        },
        "binary": _image("g1"),
        "gguf_sha256": paired_watch.MODEL_SHA256,
    }
    screen = {
        **profile,
        "protocol": ttft_policy.POOLED,
        "baseline": dict(ttft_policy.DEFAULT),
        "champion": sha(encode(champion)),
        "rows": [],
    }
    calls = []
    args = SimpleNamespace(
        model=tmp_path / "model",
        build=tmp_path / "build",
        state=tmp_path / "state",
        bindings=tmp_path / "bindings",
        timeout=100,
    )
    for k, v in (
        ("MMQ", sha(b"j8")),
        ("PAIR", sha(b"j16")),
        ("LIVE", sha(b"ticket")),
        ("SHORT", ttft_policy.SHORT_WAVE),
    ):
        monkeypatch.setenv("IRONMULE_PROFILE_" + k, v)
    monkeypatch.setattr(cuda_dream, "_hardware", lambda: champion["hardware"])
    monkeypatch.setattr(cuda_dream, "file_sha256", lambda _: paired_watch.MODEL_SHA256)
    monkeypatch.setattr(cuda_dream, "_binary", lambda _: _image("screen"))
    monkeypatch.setattr(
        probe.review,
        "probe",
        lambda engine, tokenizer, *, candidate, expected: _answers(
            "candidate" if candidate else "control", expected
        ),
    )

    # Exercise the actual subprocess launcher, environment and worker entry.
    # Only the process, device and native engine are simulated.
    def verified(directory, frozen, **checks):
        if checks:
            if frozen == champion["binary"]:
                assert checks == {"mixed_plan": None}
            elif frozen == _image("screen"):
                assert checks == {"mixed_plan": "screen"}
            else:
                assert checks["mixed_plan"]["rows"] == 4
        monkeypatch.setattr(
            ggml_binary, "loaded_objects", lambda _: layout_policy.native(frozen)
        )
        return directory / "bin"

    def engine(*args, **kwargs):
        return SimpleNamespace(
            recurrent=True,
            gpu_layers=49,
            prefix_reuse=False,
            _argmax_only=object(),
            prefill_batch=True,
            settings={"kv_unified": False, "flash_attn": True},
            L=SimpleNamespace(llama_cpp=SimpleNamespace(_lib=object())),
            _moe_burst=os.environ["IRONMULE_MOE_BURST"] == "1",
            close=lambda: None,
        )

    def launch(argv, *, env, stdout, stderr, start_new_session):
        assert (
            argv[1:3] == ["-m", "lab.portable_gpu.strategy_probe"] and start_new_session
        )
        calls.append(Path(stderr.name).name.removesuffix(".stderr.log"))
        with patch.dict(os.environ, env, clear=True):
            result = strategy_probe.probe(args.model)
        return SimpleNamespace(
            pid=1234,
            poll=lambda: 0,
            returncode=0,
            communicate=lambda timeout: (encode(result), None),
        )

    monkeypatch.setattr(ggml_engine, "GgmlEngine", engine)
    monkeypatch.setattr(
        gguf_tokenizer, "GgufTokenizer", lambda _: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(generation_build, "_verified", verified)
    monkeypatch.setattr(strategy_search.subprocess, "Popen", launch)
    monkeypatch.setattr(strategy_search.os, "killpg", lambda *_: None)
    monkeypatch.setenv("IRONMULE_LIVE_PREFLIGHT", "untrusted")
    return (args, tmp_path, champion, screen), calls


def test_preflight_separate_from_search_and_confirmed_on_scalar_image(
    live, monkeypatch
):
    inputs, calls = live
    _, _, parent, screen = inputs
    receipt = probe.run(*inputs)
    assert calls == ["live-screen-control", "live-screen-candidate"]
    assert screen["rows"] == [] and "timing" not in repr(receipt)
    assert receipt["candidate"]["submissions"]["rows"] == [52, 29]
    assert receipt["serving_authorized"] is receipt["g2"] is False
    plan = {**ttft_policy.DEFAULT, "rows": 4, "burst": 1, "stripe": 8, "packed": 1}
    monkeypatch.setattr(ttft_policy, "winner", lambda _: plan)
    screen.update(live_preflight=receipt, rows=[{"plan": plan}])
    with pytest.raises(ValueError, match="specialization"):
        probe.run(*inputs, plan=plan)
    monkeypatch.setattr(cuda_dream, "_binary", lambda _: _image("selected"))
    with pytest.raises(ValueError, match="specialization"):
        probe.run(*inputs, plan={**plan, "rows": 1})
    confirmed = probe.run(*inputs, plan=plan)
    assert calls == [
        "live-screen-control",
        "live-screen-candidate",
        "live-specialist-control",
        "live-specialist-candidate",
    ]
    assert (
        probe.verify(confirmed, parent, screen, _image("selected"), plan=plan)
        == confirmed
    )
    with pytest.raises(ValueError):
        probe.verify(receipt, parent, screen, _image("selected"), plan=plan)
    confirmed["candidate"]["answers"][0] = confirmed["control"]["answers"][0] = sha(
        b"changed"
    )
    with pytest.raises(ValueError, match="reference"):
        probe.verify(confirmed, parent, screen, _image("selected"), plan=plan)


@pytest.mark.parametrize(
    "fault",
    [
        "reversed",
        "swapped",
        "ticket",
        "native",
        "device",
        "timing",
        "answer",
        "control",
        "dispatch",
        "partial",
        "boolean",
        "plan",
        "request",
    ],
)
def test_changed_preflight_is_ineligible(live, fault):
    inputs, _ = live
    _, _, parent, screen = inputs
    data = probe.run(*inputs)
    row = data["candidate"]
    if fault == "reversed":
        row["snapshots"][1]["rows"].update({"52": 0, "29": 39})
    elif fault == "swapped":
        row["binary"] = parent["binary"][probe.CUDA]
    elif fault == "ticket":
        row["ticket"] = sha(b"older")
    elif fault == "native":
        row["native"]["backend/CPU"] = sha(b"unassigned")
    elif fault == "device":
        row["hardware"] = sha(b"changed")
    elif fault == "timing":
        data["control"]["elapsed"] = 1
    elif fault == "answer":
        row["answers"].reverse()
    elif fault == "control":
        data["control"]["snapshots"] = row["snapshots"]
    elif fault == "dispatch":
        row["submissions"]["j8"] = 77
    elif fault == "partial":
        row["snapshots"].pop()
    elif fault == "boolean":
        row["snapshots"][2]["j16"] = False
    elif fault == "plan":
        row["plan"]["burst"] = 0
    else:
        data["g2"] = True
    with pytest.raises(ValueError):
        probe.verify(data, parent, screen, _image("screen"))


def test_check_before_either_worker_and_stop_on_first_failure(live, monkeypatch):
    inputs, calls = live
    monkeypatch.setattr(cuda_dream, "_hardware", lambda: {"device_sha256": sha(b"new")})
    with pytest.raises(ValueError, match="hardware"):
        probe.run(*inputs)
    assert calls == []
    monkeypatch.setattr(cuda_dream, "_hardware", lambda: inputs[2]["hardware"])
    monkeypatch.setattr(probe.review, "probe", lambda *a, **kw: {"role": "control"})
    with pytest.raises(ValueError, match="answers"):
        probe.run(*inputs)
    assert calls == ["live-screen-control"]


def test_preflight_marker_never_leaks_into_timed_or_legacy_workers(live, monkeypatch):
    inputs, _ = live
    args, folder, champion, screen = inputs
    seen = []

    def timed(model):
        assert model == args.model
        assert "IRONMULE_LIVE_PREFLIGHT" not in os.environ
        seen.append(os.environ.get("IRONMULE_PROFILE_LIVE"))
        return {"timed": True}

    monkeypatch.setattr(strategy_probe, "probe", timed)
    for i in range(2):
        if i:
            monkeypatch.delenv("IRONMULE_PROFILE_LIVE")
        sample = strategy_search._probe(
            args,
            folder,
            screen["baseline"],
            "screen-0",
            frozen=champion["binary"],
            profile_role="control",
            paired_prefix=ttft_policy.PREFIX,
        )
        assert sample == {"timed": True}
    assert seen == [sha(b"ticket"), None]
    with pytest.raises(ValueError):
        strategy_search._probe(
            args,
            folder,
            screen["baseline"],
            "live-screen-control",
            frozen=champion["binary"],
            profile_role="control",
            paired_prefix=ttft_policy.PREFIX,
            preflight=True,
        )
    assert len(seen) == 2


def test_replay_rejects_relabelled_screen_before_worker(live):
    inputs, calls = live
    screen = inputs[-1]
    screen["profile_live"]["study"] = sha(b"other-study")
    with pytest.raises(ValueError):
        probe.run(*inputs)
    assert not calls
