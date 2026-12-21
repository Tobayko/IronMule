"""Private worker receipts only. These small fixtures make no inference claim."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ironmule import experience
from ironmule._experience_store import encode, sha
from lab.portable_gpu import pair_first_study as study
from lab.portable_gpu import pair_first_worker as probe
from tests.engine.test_pair_first_guard import _wave


def _batch():
    return SimpleNamespace(n_tokens=4, n_seq_id=[1] * 4, logits=[0, 1, 0, 1],
                           pos=[0, 1, 0, 1], token=[7, 8, 9, 10], seq_id=[[0], [0], [1], [1]])


def _trace():
    return probe.Trace([{"max_tokens": 4}] * 3, [[7, 8], [9, 10], [11, 12]], "B", 2, "late", {5})


@pytest.mark.parametrize("fault", ["wrong-id", "crossed", "wrong-position", "shared", "native", "partial"])
def test_failed_calls_never_become_pair_receipts(fault):
    trace = _trace()
    batch = _batch()
    native = Mock(return_value=[1, 2])
    if fault == "wrong-id":
        batch.token[3] = 9
    elif fault == "crossed":
        batch.seq_id[1] = [1]
    elif fault == "wrong-position":
        batch.pos[1] = 2
    elif fault == "shared":
        batch.n_seq_id[2] = 2
    elif fault == "native":
        native.side_effect = RuntimeError
    else:
        native.return_value = [1]
    with pytest.raises(RuntimeError if fault == "native" else ValueError):
        trace.decode(native)(batch, [1, 3])
    assert native.call_count == int(fault in ("native", "partial"))
    assert not trace.events and not trace.slots and not any(trace.native)


def test_native_continuation_must_belong_to_slot_and_match_last_pick():
    trace = _trace()
    trace.decode(lambda *a: [1, 2])(_batch(), [1, 3])
    assert trace.events == [{"kind": "pair", "items": [0, 1], "slots": [0, 1], "rows": 4}]
    with pytest.raises(ValueError, match="cold layout"):
        trace._rows(_batch(), [1, 3])
    batch = SimpleNamespace(n_tokens=2, n_seq_id=[1, 1], logits=[1, 1], pos=[2, 2],
                            token=[2, 1], seq_id=[[0], [1]])
    with pytest.raises(ValueError, match="decode continuation"):
        trace._rows(batch, [0, 1])
    batch.token = [1, 2]
    trace.decode(lambda *a: [5, 6])(batch, [0, 1])
    assert trace.native == [[1, 5], [2, 6], []] and len(trace.events) == 1
    trace.sent[0] = [1, 5]
    frame = {"type": "done", "batch_id": "isolated", "request_id": "0", "prompt_tokens": 2,
             "completion_tokens": 2, "engine": {"computed_tokens": 2, "delivery": "streamed"},
             "variant": "current_engine", "prompt_ids_sha256": sha(encode([7, 8])), "finish_reason": "length"}
    with pytest.raises(ValueError, match="stop reason"):
        trace.emit(frame)
    assert trace.slots == {0: 0, 1: 1}
    trace.emit(dict(frame, finish_reason="stop"))
    assert trace.slots == {1: 1} and trace.retired == [[0, 0, 2]]


_TOKENIZER = SimpleNamespace(eos_token_ids=(8,), n_vocab=9, decode=lambda ids: "".join(map(str, ids)))
_NATIVE = dict.fromkeys(study._LIBS, "1" * 64)


def _fixtures(monkeypatch, mismatch=None):
    task = SimpleNamespace(limit=4, grade=lambda text: text == "11")

    def prompts(tokenizer, seed, four):
        template = _wave("A", 0 if four else 1, 3 if four else 7)
        return [(task, n, h) for n, h in zip(template["lengths"], template["prompts"], strict=True)]

    monkeypatch.setattr(study, "_prompts", prompts)
    results = {}
    for seed, order in study._STUDIES:
        groups = []
        for split, release in study._DESIGN:
            rows = []
            for arm in order:
                wave = _wave(arm, 0 if split == 3 else 1, split, release)
                ids = [[1, 1, 8] for _ in wave["lengths"]]
                if mismatch == arm or mismatch == "all":
                    ids[0] = [1, 2, 8]
                wave["outputs"] = [sha(encode([t, "stop", _TOKENIZER.decode(t[:-1])])) for t in ids]
                rows.append([wave, ids])
            groups.append(rows)
        results[f"{seed}.json"] = encode({"cases": groups, "seed": seed, "native": _NATIVE,
                                         "model": study._MODEL}) + b"\n"
    return results


@pytest.mark.parametrize("diff", [None, "A", "B", "AA", "all"])
def test_grade_is_distinct_from_control_agreement(monkeypatch, diff):
    report = study.review(_fixtures(monkeypatch, diff), _TOKENIZER, _NATIVE)
    assert report["per_arm"] == 200 and report["different_prompts"] == 16
    assert report["all_equal"] == (200 if diff in (None, "all") else 186)
    assert report["candidate_equal_aa"] == (186 if diff in ("B", "AA") else 200)
    assert report["correct"]["B"] == (186 if diff in ("B", "all") else 200)
    assert report["exact_and_correct"] is (diff is None)
    assert report["performance_evidence"] is report["serving_authorized"] is False


@pytest.mark.parametrize("fault", ["missing", "extra", "duplicate", "seed", "gpu", "model", "context",
                                   "truncated", "middle-stop", "overrun", "boolean", "vocab", "stream", "order"])
def test_receipts_need_complete_canonical_native_evidence(monkeypatch, fault):
    import json

    results = _fixtures(monkeypatch)
    key = "44117.json"
    data = json.loads(results[key])
    wave, tokens = data["cases"][0][0]
    if fault == "missing":
        data["cases"].pop()
    elif fault == "extra":
        data["promote"] = True
    elif fault == "seed":
        data["seed"] = 44021
    elif fault == "gpu":
        data["native"]["backend/CUDA"] = "0"*64
    elif fault == "model":
        data["model"] = "2"*64
    elif fault == "order":
        data["cases"][0].reverse()
    elif fault == "context":
        wave["prompts"].reverse()
    elif fault == "stream":
        wave["outputs"][0] = "2"*64
    elif fault != "duplicate":
        tokens[0] = {"truncated": [1, 1], "middle-stop": [1, 8, 8], "overrun": [1, 1, 1, 1, 8],
                     "boolean": [True, 1, 8], "vocab": [9, 1, 8]}[fault]
    results[key] = encode(data) + b"\n"
    if fault == "duplicate":
        results[key] = b'{"seed":44117,' + results[key][1:]
    with pytest.raises(ValueError):
        study.review(results, _TOKENIZER, _NATIVE)


def test_restart_does_not_replace_history_or_allow_device_drift(tmp_path):
    root = tmp_path / "private"
    memory = experience.Memory(root)
    source = memory.append("suggestion", {}, {})
    scope, result, raw = {"device": "CPU"}, {"serving_authorized": False}, {"a.json": b"{}"}
    assert study._record(memory, source, scope, result, raw, False) == result
    after = experience.Memory(root)
    assert study._record(after, source, scope, result, raw, True) == result
    for changed in ((source, {"device": "GPU"}, result, raw), (source, scope, {"serving_authorized": True}, raw),
                    (source, scope, result, {"a.json": b"[]"}), ("0"*64, scope, result, raw)):
        with pytest.raises(ValueError):
            study._record(after, *changed, True)
    assert len(list(after.entries(kind=study.KIND))) == 1


def test_fresh_processes_keep_provider_secrets_and_overrides_out(monkeypatch, tmp_path):
    for k in ("IRONMULE_GGML_BINDINGS", "LLAMA_CPP_LIB_PATH"):
        monkeypatch.setenv(k, str(tmp_path))
    for k in ("RUNPOD_API_KEY", "LD_PRELOAD", "IRONMULE_MOE_TRIPLE", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(k, "forbidden")

    def run(cmd, **kwargs):
        env = kwargs["env"]
        assert kwargs["timeout"] == 840 and kwargs["check"] is True
        assert env["CUDA_VISIBLE_DEVICES"] == "-1" and env["IRONMULE_GGML_GPU_LAYERS"] == "0"
        assert not any(key in env for key in ("RUNPOD_API_KEY", "LD_PRELOAD", "IRONMULE_MOE_TRIPLE"))
        return SimpleNamespace(stdout=cmd[-1].encode())

    monkeypatch.setattr(study.subprocess, "run", run)
    pins = study._sources()
    assert study._collect(tmp_path, pins) == {"44021.json": b"44021", "44117.json": b"44117", "pinned.sha256": pins}
    with pytest.raises(ValueError, match="drift"):
        study._collect(tmp_path, pins + b" ")
