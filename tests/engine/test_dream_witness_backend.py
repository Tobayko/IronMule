"""Catch link-/load-only successes accidentally promoted to device evidence."""

import json
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from ironmule._experience_store import encode
from lab.portable_gpu import dream_witness_attest as verify
from lab.portable_gpu import dream_witness_backend as build
from lab.portable_gpu import dream_witness_runtime as runtime


def test_reject_stub_and_wrong_dependencies_before_any_device_probe():
    pins = build.base.LINK_INPUTS
    with pytest.raises(ValueError, match="stub or unknown"):
        runtime.bind_live(None, None, None, None, None, pins)
    for driver in ("", None, 0, "F" * 64, runtime.STUB):
        with pytest.raises(ValueError, match="stub or unknown"):
            runtime.require_driver({**pins, "libcuda.so.1": driver})
    for name in set(pins) - {"libcuda.so.1"}:
        with pytest.raises(ValueError, match="changed runtime"):
            runtime.require_driver({**pins, "libcuda.so.1": "a" * 64, name: "c" * 64})


def test_fake_driver_name_on_host_is_not_a_mapping(tmp_path):
    path = tmp_path / "libcuda.so.1"
    path.write_bytes(b"not a mapped library")
    with pytest.raises(ValueError, match="dependency mapping"):
        runtime.dependencies(
            {path.name: runtime.sha(path.read_bytes())}, {path.name: path}
        )


def test_wrong_mapped_file_and_duplicate_address_cannot_hide_behind_abi(
    monkeypatch, tmp_path
):
    path = tmp_path / "libcuda.so.1"
    path.write_bytes(b"fake fixture")
    st = path.stat()
    identity = (st.st_dev, st.st_ino)
    row = f"100-200 r--p 00000000 00:01 1 {path}\n"
    text = row
    monkeypatch.setattr(Path, "read_text", lambda self: text)
    maps = {0x100: identity}
    monkeypatch.setattr(runtime.registry, "_mappings", lambda: maps)
    pins = {path.name: runtime.sha(path.read_bytes())}
    paths = {path.name: path}
    assert runtime.dependencies(pins, paths) == pins
    maps[0x100] = (identity[0], identity[1] + 1)
    with pytest.raises(ValueError, match="dependency mapping"):
        runtime.dependencies(pins, paths)
    maps[0x100] = identity
    text += row.replace("100-200", "300-400").replace(
        str(path), "/another/libcuda.so.1"
    )
    with pytest.raises(ValueError, match="dependency mapping"):
        runtime.dependencies(pins, paths)


def test_loader_refuses_missing_functions_wrong_reader_and_boolean_coercion():
    proof = runtime.expected()
    report = runtime.offline(encode(proof) + b"\n")
    assert report["driver_stub"] and not any(
        report[k]
        for k in (
            "launch_authorized",
            "serving_authorized",
            "device_execution",
            "performance_evidence",
        )
    )
    for patch in (
        {"backend": "0" * 64},
        {"same_mapping": 1},
        {"rejected": proof["functions"][1:]},
        {"inactive_rejections": 13},
        {"driver_stub": False},
        {"device_execution": True},
    ):
        with pytest.raises(ValueError, match="unverified mapping"):
            runtime.offline(encode({**proof, **patch}) + b"\n")
    with pytest.raises(ValueError, match="unverified mapping"):
        runtime.offline(encode(proof)[:-1] + b',"same_mapping":true}\n')
    assert set(json.loads(runtime.loader_command()[-1])) == set(runtime.PREVIOUS)
    assert set(runtime.PREVIOUS).isdisjoint(proof["functions"])


def test_trailing_or_unbounded_inspection_data_never_proves_a_route():
    first = zlib.compress(b"inspect")
    assert verify.report("nm", first) == b"inspect"
    for blob in (
        first[:-2],
        first + zlib.compress(b"other"),
        zlib.compress(b" \0"),
        zlib.compress(b" " * ((8 << 20) + 1)),
    ):
        with pytest.raises(ValueError, match="invalid inspection"):
            verify.report("nm", blob)


def test_inactive_validator_actually_detects_handler_accepting_invalid_rank():
    class Entry:
        def __call__(self, *args):
            return int(len(args) > 5 and args[5] == 8)

    with pytest.raises(ValueError, match="accepted invalid geometry"):
        runtime.check_inactive(
            SimpleNamespace(ironmule250_begin=Entry(), ironmule250_end=Entry())
        )


def test_private_replay_requires_real_image_before_claim_or_object_read():
    for blob in (b"", b"synthetic", b"\x7fELF\x02\x01\x01" + bytes(500)):
        with pytest.raises(ValueError, match="unexpected diagnostic image"):
            verify.private_image({}, blob, [])
        with pytest.raises(ValueError):
            build.linked_payload(blob)
    with pytest.raises(ValueError, match="unverified backend inputs"):
        build.plan({name: key.encode() for name, key in build.INPUTS.items()})
