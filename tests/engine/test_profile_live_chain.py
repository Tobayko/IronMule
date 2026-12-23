"""Focused CPU tests of J16 scatter evidence, gate coordinates and transfer integrity."""

from __future__ import annotations

import os
import struct
import subprocess
import uuid

import numpy as np
import pytest
from ironmule._experience_store import sha
from lab.portable_gpu import profile_live_chain as chain
from lab.portable_gpu import profile_live_pair as q
from lab.portable_gpu import profile_live_pair_build as builder


def _parent():
    cells = [
        {
            "rows": n,
            "block": b,
            "order": order,
            "case": i,
            "A": 100,
            "B": 80,
            "AA": 90,
            "gain": 1 - 80 / 90,
        }
        for n in chain.mixed.panel.ROWS
        for b in range(3)
        for order in q.frames.ORDERS
        for i in range(3)
    ]
    return dict(
        version=chain.mixed.panel.VERSION,
        manifest=chain.mixed.PIN,
        wins=198,
        losses=0,
        ties=0,
        isolated_pick="live-y",
        comparisons=cells,
        **q.DENY,
    )


@pytest.mark.parametrize(
    "damage",
    [
        "tie",
        "AA",
        "B",
        "swap",
        "missing",
        "wrong-case",
        "foreign",
        "authority",
        "nonfinite",
    ],
)
def test_summary_alone_never_unlocks_j16(damage):
    report = _parent()
    chain._ready(report)
    cells = report["comparisons"]
    if damage == "tie":
        cells[-1]["AA"] = cells[-1]["B"]
    elif damage == "AA":
        cells[-1]["AA"] = 79
    elif damage == "B":
        cells[0]["B"] = 95
    elif damage == "swap":
        cells[0], cells[9] = cells[9], cells[0]
    elif damage == "missing":
        cells.pop()
    elif damage == "wrong-case":
        cells[-1]["case"] = 1
    elif damage == "foreign":
        report["manifest"] = chain.PIN
    elif damage == "nonfinite":
        cells[50]["A"] = float("nan")
    else:
        report["serving_authorized"] = True
    with pytest.raises(ValueError):
        chain._ready(report)


def test_native_code_adds_one_untimed_challenge_after_all_events():
    for key in q.pair.ARMS:
        source = builder.program(key)
        assert source.count(b"cudaGraphLaunch(exec, stream)") == 3
        assert source.index(b"emit(times, sizeof(times))") < source.index(
            b"shuffled = ids"
        )
        assert source.count(b"cudaEventRecord(start, stream)") == 1
        assert source.count(b"cudaEventRecord(stop, stream)") == 1
        assert (
            b"cudaGraphNodeTypeKernel" in source
            and b"cudaGraphKernelNodeGetParams" in source
        )
        assert b"require(!std::memcmp(direct.data(), checked.data(), bytes));" in source
        assert b"require(!std::memcmp(&direct" in source
        assert q.TAGS[key] == builder.TAGS[key]


# Exercise the exact host-side C++ in both generated workers. The CPU
# substitute only handles transport and stores indexed rows by the new map.
_CPP = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
constexpr int slots=2384,rows=512,guard=32,repeats=41;
constexpr unsigned observed=0x50414952,im_submissions=2;
unsigned char im_nonce[32];
#define CUDA_CHECK(call) call
#define require(expr) assert(expr)
#define cudaMemcpyAsync(dst,src,bytes,kind,stream) std::memcpy(dst,src,bytes)
#define cudaMemsetAsync(dst,value,bytes,stream) std::memset(dst,value,bytes)
#define cudaStreamSynchronize(stream) ((void)0)
#define cudaGraphLaunch(exec,stream) replay(base,map)
void emit(const void *p, size_t size) { assert(std::fwrite(p,1,size,stdout)==size); }
void replay(float *base,const int *map) {
    for(int i=0;i<slots;i++) {
        assert(map[i]>=0 && map[i]<slots);
        for(int j=0;j<rows;j++) base[guard+rows*map[i]+j]=float(i*rows+j+1);
    }
}
std::vector<float> read_output(float *base,const std::vector<int>& ids, int) {
    for(int i=0;i<slots;i++) for(int j=0;j<rows;j++)
        assert(base[guard+ids[i]*rows+j]==float(i*rows+j+1));
    return {base,base+2*guard+slots*rows};
}
int main() {
    unsigned im_case=0;
    for(int i=0;i<3;i++) {
        assert(std::fread(im_nonce,1,32,stdin)==32);
        std::vector<int> ids(slots+15);
        for(int j=0;j<slots;j++) ids[j]=(37*j+97*i)%slots;
        std::vector<int> temp=ids;
        auto map=temp.data();
        std::vector<float> direct(2*guard+slots*rows),out(direct.size());
        auto base=out.data();
        size_t bytes=out.size()*sizeof(float);
        replay(direct.data(),ids.data());
        int ref=0;
@PROBE@
    }
    assert(im_case==3);
}
"""


def test_generated_native_scatter_matches_independent_inverse(tmp_path):
    nonces = [bytes(32), bytes([255]) * 32, bytes(range(32))]
    source = tmp_path / "probe.cpp"
    source.write_text(_CPP.replace("@PROBE@", builder._PROBE))
    exe = tmp_path / "probe"
    env = {"PATH": os.defpath, "TMPDIR": str(tmp_path)}
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            str(source),
            "-o",
            str(exe),
        ],
        env=env,
        check=True,
        timeout=30,
    )
    raw = subprocess.check_output([exe], input=b"".join(nonces), env=env, timeout=30)
    expected = []
    for case, nonce in enumerate(nonces):
        data = np.arange(1, 2384 * 512 + 1, dtype="<f4").reshape(2384, 512)
        output = np.empty_like(data)
        output[(np.arange(2384) * 37 + 97 * case) % 2384] = data
        expected.append(q._witness(q.pair.MODE, case, nonce, output.tobytes()))
    assert raw == b"".join(expected) and len(raw) == 3 * (56 + 128)


@pytest.mark.parametrize(
    "damage",
    [
        "tag",
        "nonce",
        "sample",
        "missing",
        "case",
        "j8",
        "submissions",
        "repeats",
        "device",
    ],
)
def test_wrong_graph_or_replay_rejected(monkeypatch, damage):
    monkeypatch.setattr(q.pair, "SIZE", 512 * 512 * 4)
    uid = bytes(range(16))
    device = sha(("GPU-" + str(uuid.UUID(bytes=uid))).encode())
    nonce = bytes(range(32))
    key = q.pair.MODE
    host = bytes(q.pair.SIZE)
    output = np.arange(q.pair.SIZE // 4, dtype="<f4").tobytes()
    body = bytearray(uid)
    for i in range(3):
        body += (
            host
            + struct.pack("<7I41f", *q.pair.GRID, *([10.0] * 41))
            + output
            + q._witness(key, i, nonce, output)
        )
    monkeypatch.setattr(q.pair, "HOST", sha(host * 3))
    assert q._parse(body, device, key, nonce)[2] == output * 3
    if damage == "missing":
        del body[-1]
    elif damage == "device":
        body[0] ^= 1
    else:
        offset = {
            "tag": 4,
            "case": 8,
            "submissions": 12,
            "j8": 16,
            "repeats": 20,
            "nonce": 24,
            "sample": 183,
        }[damage]
        body[-q.EXTRA + offset] ^= 1
    with pytest.raises(ValueError):
        q._parse(body, device, key, nonce)


def test_all_54_series_are_unique_even_with_distinct_whole_frames(monkeypatch):
    monkeypatch.setattr(q.pair, "SIZE", 512 * 512 * 4)
    spec = {"arms": {arm: {"binary": sha(arm.encode())} for arm in q.pair.ARMS}}
    session = sha(b"session")
    host, output = bytes(3 * q.pair.SIZE), bytes(3 * q.pair.SIZE)
    entries = []
    for k, step in enumerate(q.pair._schedule()):
        key = step[3]
        binary = spec["arms"][key]["binary"]
        nonce = q._nonce(session, step, binary)
        clocks = [
            struct.pack("<7I41f", *q.pair.GRID, *([float(k * 3 + i + 1)] * 41))
            for i in range(3)
        ]
        body = b"".join(
            bytes(q.pair.SIZE)
            + c
            + bytes(q.pair.SIZE)
            + q._witness(key, i, nonce, bytes(q.pair.SIZE))
            for i, c in enumerate(clocks)
        )
        entries.append(q._entry(step, binary, b"".join(clocks), body, nonce))
    assert len(q._records(entries, spec, host, output, session)) == 18
    entries[-1]["clocks"] = entries[-1]["clocks"][:-384] + entries[0]["clocks"][:384]
    with pytest.raises(ValueError, match="reused timing"):
        q._records(entries, spec, host, output, session)
