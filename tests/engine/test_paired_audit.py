"""An external observation can inform research. It cannot grant local qualification."""
from pathlib import Path

import pytest

from lab.portable_gpu import paired_audit as audit

ROOT = Path(__file__).resolve().parents[2] / "evidence" / "comparison"


def test_replay_rejects_an_earlier_workload_even_when_the_gguf_and_tokenizer_match():
    gguf = audit.read(ROOT / "qwen3-32b-l40s-20261118.json")
    native = audit.read(ROOT / "qwen3-32b-l40s-native-awq-20261118.json")
    assert gguf["artifacts"]["gguf_sha256"] == native["artifacts"]["gguf"]["sha256"] == audit.GGUF[4]
    assert gguf["artifacts"]["tokenizer_sha256"] == native["artifacts"]["tokenizer"]["sha256"] == audit.TOKEN_HASH
    for report in gguf, native:
        with pytest.raises(ValueError):
            audit.audit(report)


@pytest.mark.parametrize("data", [b'{"status":"error","status":"complete"}',
                                  b'{"elapsed_seconds":1e9999}', b'{"wall_s":NaN}'])
def test_report_cannot_hide_a_duplicate_key_or_nonfinite_latency(tmp_path, data):
    f = tmp_path / "input.json"
    f.write_bytes(data)
    with pytest.raises(ValueError):
        audit.read(f)


def test_sorting_answer_keys_preserves_integer_totals_and_an_extra_occurrence():
    doc = {"comparison": {"lost_answers": ["q3", "q1", "q3"]}, "by_load": {"lost_answers": 3}}
    normal = audit._normalized(doc)
    assert normal["by_load"]["lost_answers"] == 3
    assert normal["comparison"]["lost_answers"] == ["q1", "q3", "q3"]
    assert doc["comparison"]["lost_answers"] == ["q3", "q1", "q3"]


def test_cuda_worker_and_nvml_must_identify_the_same_full_device_before_aliasing():
    name = "GPU-DEADBEEF-dead-beef-babe-0123456789ab"
    raw = "deadbeefdeadbeefbabe0123456789ab"
    assert audit.same_device(name, raw)
    for wrong in (raw[:-1], raw[:-1] + "c", raw + "0", name, None):
        assert not audit.same_device(name, wrong)
    assert not audit.same_device(name.replace("-", "", 2), raw)
    alias = "GPU-ampere-pair-20261230"
    assert audit.same_device(alias, alias)
    assert not audit.same_device(alias, raw)
    assert not audit.same_device(name, alias)
    assert not audit.same_device(alias, alias + "-other")
