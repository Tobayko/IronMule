"""Fault injection for MMVQ frame and archive verification. No GPU measurements."""
import base64
import copy
import struct
import subprocess
import sys

import pytest

from ironmule import layout_codegen, layout_policy, ttft_policy
from ironmule._experience_store import sha
from lab.portable_gpu import mmvq_check as check
from lab.portable_gpu import mmvq_oracle as oracle


def _libs(c):
    return dict.fromkeys(layout_policy.NATIVE.values(), c*64)


def _fixture():
    header = {"bits": [0, 1, 2], "sha256": layout_codegen.digest((0, 1, 2)),
              "parent": "a"*64, "routing": "c"*64}
    plan = dict(ttft_policy.DEFAULT, stripe_map=[0, 8, 32], layout=header)
    scope = {"hardware": {"cc": "8.6", "device_sha256": "d"*64},
             "runtime": {"mmvq_oracle": check.VERSION}, "binary": _libs("f"), "strategy": plan}
    parent = {"binary": _libs("a")}
    build = {"nvcc": "12.8.93", "binary": "6"*64}
    receipt = check._report(scope, parent, _libs("0"), build, True, b"".join(oracle.expected()))
    return {"scope": scope, "champion": parent, "mmvq_test": receipt}


def test_counter_and_geometry_require_each_real_graph_and_no_unselected_grid():
    assert sha(check.SOURCE.read_bytes()) == check.PIN
    plan = _fixture()["scope"]["strategy"]
    frames = oracle.frames(plan, True)
    assert frames[0] == [12, 512, 2, 0, 256, 8, 1, 0, 0, 0, 0]
    assert frames[5] == [12, 512, 3, 0, 256, 8, 1, 0, 0, 0, 0]
    assert frames[10] == [12, 512, 4, 8, 8, 8, 32, 1, 0, 1, 1]
    assert frames[12] == [14, 65, 4, 8, 8, 8, 5, 1, 0, 1, 1]
    assert frames[13] == [12, 65, 4, 8, 8, 9, 5, 1, 0, 1, 1]
    assert frames[14] == [13, 16, 4, 8, 8, 8, 1, 0, 0, 0, 0]
    assert frames[16] == [13, 2048, 8, 32, 32, 8, 32, 1, 0, 1, 1]
    assert frames[18] == [12, 65, 8, 32, 32, 9, 2, 1, 0, 1, 1]
    assert oracle.frames({"stripe": 8}, True)[0] == [12, 512, 2, 0, 8, 8, 32, 0, 0, 0, 0]
    assert oracle.frames({"stripe": 32}, True)[5] == [12, 512, 3, 0, 32, 8, 8, 0, 0, 0, 0]
    parts = [oracle.FRAME.pack(*frame)+ref for frame, ref in zip(frames, oracle.expected(), strict=True)]
    raw = b"".join(parts)
    assert oracle.parse(raw, plan, True)[0] == frames
    for damaged in (raw[:-1], raw+b"x", b"".join(parts[5:]+parts[:5])):
        with pytest.raises(ValueError, match="MMVQ"):
            oracle.parse(damaged, plan, True)
    for i, j in ((10, 6), (10, 7), (10, 8), (10, 9), (10, 10), (18, 10), (5, 3), (13, 5), (14, 7), (16, 4)):
        changed = bytearray(raw)
        changed[sum(map(len, parts[:i])) + 4*j] ^= 1
        with pytest.raises(ValueError, match="grid"):
            oracle.parse(changed, plan, True)
    with pytest.raises(ValueError, match="grid"):
        oracle.parse(raw, plan, False)


def test_replay_binds_frozen_images_parent_device_and_rejects_cpu_evidence():
    data = _fixture()
    check.check_receipt(data)
    check.bind_original(data, _libs("0"))
    with pytest.raises(ValueError, match="calibration"):
        check.bind_original(data, _libs("7"))
    for damage in ("no proof", "host", "earlier", "wrong device", "map", "build", "graph", "typed",
                   "protocol", "library", "original", "downgrade", "unrelated"):
        bad = copy.deepcopy(data)
        receipt = bad["mmvq_test"]
        if damage == "no proof":
            del bad["mmvq_test"]
        elif damage == "host":
            receipt["device"] = False
        elif damage == "earlier":
            bad["champion"]["binary"] = _libs("9")
        elif damage == "wrong device":
            bad["scope"]["hardware"]["device_sha256"] = "3"*64
        elif damage == "map":
            bad["scope"]["strategy"]["stripe_map"] = [0, 32, 8]
        elif damage == "build":
            receipt["build"]["binary"] = ""
        elif damage == "graph":
            receipt["arms"][2]["frames"][10][-1] = 0
        elif damage == "typed":
            receipt["arms"][2]["frames"][10][-1] = True
        elif damage == "protocol":
            bad["scope"]["runtime"]["mmvq_oracle"] = "old"
        elif damage == "library":
            bad["scope"]["binary"]["libggml-base.so"] = "8"*64
        elif damage == "original":
            receipt["inputs"]["original"] = _libs("3")
        elif damage == "downgrade":
            del bad["scope"]["runtime"]["mmvq_oracle"]
            del bad["mmvq_test"]
        else:
            del bad["scope"]["strategy"]
        with pytest.raises(ValueError, match="MMVQ"):
            check.check_receipt(bad)


def test_recomputes_every_value_even_if_all_output_hashes_match():
    data = _fixture()
    check.check_receipt(data)
    receipt = data["mmvq_test"]
    expected = b"".join(oracle.expected())
    assert len(expected) == 4*369121
    for i, value in ((0, 1.), (1, float("nan")), (2, float("inf")), (3, -5.), (4, 1e-12), (19, 1.)):
        corrupted = bytearray(expected)
        end = sum(map(len, oracle.expected()[:i+1]))
        struct.pack_into("<f", corrupted, end-4, value)
        receipt["values"] = base64.b64encode(corrupted).decode("ascii")
        for arm in receipt["arms"]:
            arm["values_sha256"] = sha(corrupted)
        with pytest.raises(ValueError, match="MMVQ"):
            check.check_receipt(data)


def test_device_mode_refuses_host_loader_before_any_compilation(tmp_path):
    data = _fixture()
    with pytest.raises(ValueError, match="loader"):
        check.experiment(tmp_path, tmp_path, data["scope"], data["champion"], _libs("0"),
                         device=True, host_libraries="/temporary")


@pytest.mark.parametrize("module", ["layout_lab", "layout_check", "mmvq_check", "generation_history"])
def test_numerical_checks_load_independently_in_fresh_workers(module):
    # A loaded controller in sys.modules can conceal a cycle on cold startup.
    subprocess.run([sys.executable, "-c", f"import lab.portable_gpu.{module}"], check=True, timeout=15)
