"""Small synthetic traces exercise validation and ranking only. No timing claims."""
import io
import json
import zipfile
from pathlib import Path

import pytest

from ironmule import experience
from ironmule._experience_store import encode, sha
from lab.portable_gpu import kernel_profile, paired_35b, paired_watch
from lab.portable_gpu import profile_dream as dream


def _archive():
    scope = {
        "hardware": {"gpu": "NVIDIA RTX A6000", "cc": "8.6", "cpu": "test", "driver": "fake",
                     "arch": "x86_64", "vram_mib": 48000, "device_sha256": "a" * 64},
        "binary": {key: "b" * 64 for key in ("backend/CUDA", "llama_backend_init", "ggml_init",
                                             "ggml_backend_reg_count")},
        "version": kernel_profile.VERSION, "torch": "fixture", "cuda": "fixture",
        "model": paired_watch.MODEL_SHA256, "serving_authorized": False,
        "workload": [paired_35b.workload_digest(s) for s in paired_35b.SEEDS],
        "source": sha(Path(kernel_profile.__file__).read_bytes()), "oracle": {"matched": 40, "fallback_batches": 3},
        "decode_limit": kernel_profile.DECODE_STEPS,
    }
    data = {"scope": scope}
    for seed in paired_35b.SEEDS:
        for case, (tasks, split) in kernel_profile.panel(seed).items():
            n = len(tasks)
            answers = [{"correct": True, "reason": "eos", "tokens": 2, "digest": "c" * 64} for _ in tasks]
            shapes = [{"prompt": 5 * n, "decode": 0, "logits": n}, {"prompt": 0, "decode": n, "logits": n}]
            if split is not None:
                shapes = [{"prompt": 5 * split, "decode": 0, "logits": split},
                          {"prompt": 5 * (n - split), "decode": split, "logits": n},
                          {"prompt": 0, "decode": n - split, "logits": n - split}]
            data[f"{seed}-{case}"] = {
                "reference": answers, "profiled": json.loads(encode(answers)), "lengths": [5] * n,
                "prompt_sha256": sha(encode([seed, n])), "full_shapes": shapes,
                "outside": {"count": 1, "duration_ns": 2000000},
                "symbols": [["void mul_mat_q<12,16>", [405, 8, 1], [32, 4, 1]],
                            ["void mul_mat_q<12,16>", [4, 8, 1], [32, 4, 1]],
                            ["void im_compact_partial<256, 64>(float const*, int, im_key*)", [2, 1, 1], [256, 1, 1]]],
                "batches": [dict(s, span_ns=5000, events=([[0, 1000, 0], [500, 1000, 1], [1650, 1500, 2]]
                             if not s["decode"] else [[0, 4000, 2]])) for s in shapes],
            }
    return data


def _pack(data):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for key, value in data.items():
            z.writestr(key + ".json", encode(value))
    return buf.getvalue()


def test_rank_by_symbol_with_independent_union_time_and_no_joint_leakage():
    raw = _pack(_archive())
    report = dream.analyze(raw, sha(raw))
    plan = report["next_investigation"]
    assert report["performance_evidence"] is report["serving_authorized"] is plan["serving_authorized"] is False
    assert plan["route"] == "inspect-mmq-specialization"
    assert len(plan["support"]) == 6 and plan["priority"] == pytest.approx(2000 / 3500)
    phases = report["waves"]["44021-2+14"]["phases"]
    assert phases["prefill"]["kernels"] == 3
    assert phases["prefill"]["sum_ns"] == 3500 and phases["prefill"]["union_ns"] == 3000
    assert phases["prefill"]["families_ns"] == {"MMQ": 2000, "argmax": 1500}
    assert phases["joint"]["sum_ns"] == phases["decode"]["sum_ns"] == 4000


def test_both_generated_argmax_passes_are_recognized_from_the_pinned_source():
    from ironmule import reduce_codegen

    source = reduce_codegen.generate([(256, 64)], default=(256, 64)).decode()
    for symbol in ("im_compact_partial", "im_compact_finish"):
        assert "void " + symbol in source and dream._family("void " + symbol + "(...)") == "argmax"
    assert dream._family("im_compact_unrelated") == "other"


def test_disagreement_and_ties_abstain_without_falling_back_to_scheduling():
    data = _archive()
    for case in kernel_profile.CASES:
        data[f"44021-{case}"]["batches"][0]["events"][2][1] = 2250
    raw = _pack(data)
    assert dream.analyze(raw, sha(raw))["next_investigation"] is None
    for case in kernel_profile.CASES:
        data[f"44021-{case}"]["batches"][0]["events"][2][1] = 2000
    raw = _pack(data)
    assert dream.analyze(raw, sha(raw))["next_investigation"] is None


def test_unknown_dominant_symbol_stays_unmapped():
    data = _archive()
    for key in list(data)[1:]:
        data[key]["symbols"][0][0] = data[key]["symbols"][1][0] = "unknown_kernel"
    raw = _pack(data)
    proposal = dream.analyze(raw, sha(raw))["next_investigation"]
    assert proposal["route"] == "inspect-unmapped-kernel" and not proposal["serving_authorized"]


@pytest.mark.parametrize("damage", [
    lambda a: a.pop("44117-tail2"),
    lambda a: a["scope"].update(model="c" * 64),
    lambda a: a["scope"].update(source="d" * 64),
    lambda a: a["scope"].update(serving_authorized=0),
    lambda a: a["scope"]["oracle"].update(matched=39),
    lambda a: a["scope"]["hardware"].update(gpu="NVIDIA A40"),
    lambda a: a["scope"]["binary"].pop("backend/CUDA"),
    lambda a: a["44117-7+9"].update(prompt_sha256="b" * 64),
    lambda a: a["44021-copy2"]["batches"].pop(),
    lambda a: a["44021-copy2"]["profiled"][0].update(digest="e" * 64),
    lambda a: a["44021-copy2"]["reference"][0].update(correct=False),
    lambda a: a["44021-copy2"]["full_shapes"][0].update(logits=1),
    lambda a: a["44021-copy4"]["batches"][0].update(prompt=1),
    lambda a: a["44117-2+14"]["batches"][0].update(events=[]),
    lambda a: a["44021-copy2"]["batches"][0]["events"][0].__setitem__(2, -1),
    lambda a: a["44021-copy2"]["batches"][0]["events"][0].__setitem__(0, True),
    lambda a: a["44021-copy2"]["batches"][0]["events"][0].__setitem__(1, 5001),
    lambda a: a["44117-7+9"]["symbols"][1][1].__setitem__(0, 0),
    lambda a: a["44117-7+9"]["symbols"].append(a["44117-7+9"]["symbols"][0]),
])
def test_rehashed_invalid_capture_cannot_advise(damage):
    data = _archive()
    damage(data)
    raw = _pack(data)
    with pytest.raises(ValueError):
        dream.analyze(raw, sha(raw))


def test_restart_requires_local_evidence_and_respects_device_binding(tmp_path):
    data = _archive()
    raw = _pack(data)
    path, state = tmp_path / "capture.zip", tmp_path / "private"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="missing checkpoint"):
        dream.replay(path, sha(raw), state, restart=True)
    result = dream.replay(path, sha(raw), state)
    assert dream.replay(path, sha(raw), state, restart=True) == result
    assert dream.replay(path, sha(raw), state) == result
    data["scope"]["hardware"]["device_sha256"] = "e" * 64
    other = _pack(data)
    path.write_bytes(other)
    with pytest.raises(ValueError, match="digest"):
        dream.replay(path, sha(raw), state)
    with pytest.raises(ValueError):
        dream.replay(path, sha(other), state, restart=True)
    memory = experience.Memory(state / "offline-kernel-profile")
    assert len(list(memory.entries())) == 1
    second = dream.replay(path, sha(other), state)
    assert second["scope_sha256"] != result["scope_sha256"] and len(list(memory.entries())) == 2
    export = memory.export(tmp_path / "import.zip")
    remote = tmp_path / "remote"
    experience.Memory(remote / "offline-kernel-profile").import_file(export)
    with pytest.raises(ValueError, match="checkpoint drift"):
        dream.replay(path, sha(other), remote, restart=True)
