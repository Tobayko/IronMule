"""QS1: the measured serving stack is filled in only for its model and a CUDA device, and never over the caller."""

import struct

from ironmule import serving_stack as qs


def _gguf(path, arch: str, *, first_key: str = "general.architecture"):
    def string(text: str) -> bytes:
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    keys = [(first_key, arch)] if first_key == "general.architecture" else [(first_key, "x"), ("general.architecture", arch)]
    body = b"GGUF" + struct.pack("<IQQ", 3, 0, len(keys))
    for key, value in keys:
        body += string(key) + struct.pack("<I", 8) + string(value)
    path.write_bytes(body)
    return path


def test_architecture_is_read_from_the_header(tmp_path):
    assert qs.gguf_architecture(_gguf(tmp_path / "a.gguf", "qwen4exp")) == "qwen4exp"
    assert qs.gguf_architecture(_gguf(tmp_path / "b.gguf", "llama", first_key="general.type")) == "llama"
    (tmp_path / "c.gguf").write_bytes(b"not a gguf")
    assert qs.gguf_architecture(tmp_path / "c.gguf") is None
    assert qs.gguf_architecture(tmp_path / "missing.gguf") is None


def test_qwen4_on_cuda_gets_the_measured_stack_and_explicit_values_win(tmp_path):
    env = {"IRONMULE_GGML_PACK": "0"}  # the caller's choice, even "off"
    name, applied = qs.apply(_gguf(tmp_path / "m.gguf", "qwen4exp"), cuda=True, environ=env)
    assert name == "qwen4-cuda"
    assert env["IRONMULE_GGML_PACK"] == "0" and "IRONMULE_GGML_PACK" not in applied
    assert env["IRONMULE_GGML_UBATCH"] == "8192" and env["IRONMULE_GGML_GATHER_ADAPT"] == "3"
    assert env["IRONMULE_KG"] == env["IRONMULE_W4"] == "0"
    assert "IRONMULE_GGML_MTP_KS" not in env  # no MTP sidecar: no draft bands


def test_mtp_bands_come_with_the_sidecar(tmp_path):
    env = {"IRONMULE_GGML_MTP": "/models/mtp.gguf"}
    qs.apply(_gguf(tmp_path / "m.gguf", "qwen4exp"), cuda=True, environ=env)
    assert env["IRONMULE_GGML_MTP_KS"] == "1:3,2:0" and env["IRONMULE_GGML_MAX_ROWS"] == "128"


def test_other_models_machines_and_the_switch_are_left_alone(tmp_path):
    for arch, cuda, extra in (("llama", True, {}), ("qwen4exp", False, {}),
                              ("qwen4exp", True, {"IRONMULE_SERVING_STACK": "0"})):
        env = dict(extra)
        assert qs.apply(_gguf(tmp_path / f"{arch}{cuda}.gguf", arch), cuda=cuda, environ=env) == (None, {})
        assert env == extra


def test_cuda_visibility_follows_offload_and_visible_devices():
    assert not qs.cuda_visible({"IRONMULE_GGML_GPU_LAYERS": "0"})
    assert not qs.cuda_visible({"CUDA_VISIBLE_DEVICES": ""})
