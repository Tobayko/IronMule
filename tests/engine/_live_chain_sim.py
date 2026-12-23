"""Private subprocess fixture. Synthetic frames only. Block subprocess and network access."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sqlite3
import struct
import sys
import uuid
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from ironmule._experience_store import DB, encode, sha
from lab.portable_gpu import profile_live_chain as chain
from lab.portable_gpu import profile_live_pair as paired
from lab.portable_gpu import profile_live_review as mixed


def guard(event, args):
    if event in ("subprocess.Popen", "os.system", "os.posix_spawn", "socket.connect"):
        raise AssertionError("no external calls")


if not __debug__ or os.environ["CUDA_VISIBLE_DEVICES"] != "-1":
    raise RuntimeError("offline assertions required")
sys.addaudithook(guard)
stage, scenario = sys.argv[1:3]
root, prior, fixture = map(Path, sys.argv[3:6])
bundle = root / "mixed"
worker = root / "paired"
state = root / "journals"
study = sha(("CPU SIMULATION " + scenario).encode())
identity = uuid.UUID(int=63)
device = sha(("GPU-" + str(identity)).encode())
card = {
    "gpu": "NVIDIA RTX A6000",
    "cc": "8.6",
    "vram_mib": 48001,
    "driver": "SIMULATION",
    "cpu": "CPU ONLY",
    "device_sha256": device,
}
parent = mixed.Review(state, study=study, device=device)
log = root / "external.json"
calls = 0
nonces = set()


def fake_launch(command, *, input, stdout, check, timeout, env):
    global calls
    assert command[1:] == ["--device"] and check and timeout == 60
    assert env["CUDA_DISABLE_PTX_JIT"] == env["CUDA_DISABLE_JIT"] == "1"
    assert env["CUDA_VISIBLE_DEVICES"] == "-1"
    is_pair = command[0].parent == worker
    mode = "fixed-pair" if is_pair else "live-y"
    key = command[0].name
    assert key == ["stock", mode, "stock", mode, "stock", "stock"][calls % 6]
    if is_pair:
        nonce = input[:32]
        assert input[32:] == (fixture / "298.bin").read_bytes()
        n = 298
        values = fixture / "298.host"
        grid = [405, 8, 1, 32, 8, 1, 42048]
    else:
        (n,) = struct.unpack_from("<I", input)
        nonce = input[4:36]
        assert command[0].parent == bundle and n == mixed.panel.ROWS[calls // 18]
        assert input[:4] + input[36:] == (prior / f"{n}.bin").read_bytes()
        values = prior / f"{n}.host"
        grid = [n + 256, 8, 1, 32, 8, 1, 40992]
    assert len(nonce) == 32 and nonce not in nonces
    nonces.add(nonce)
    parts = [identity.bytes]
    for case, data in enumerate(
        np.fromfile(values, dtype="<f4").reshape(3, n * 8, 512)
    ):
        dst = (np.arange(n * 8) * 37 + 97 * case) % (n * 8)
        scattered = np.empty_like(data)
        scattered[dst] = data
        candidate = key == mode
        t = 180 if candidate else 200
        if case == 2 and (
            (is_pair and calls == 17 and scenario == "last-tie")
            or (not is_pair and calls == 197 and scenario == "j8-loss")
        ):
            t = 180 if is_pair else 170
        clock = struct.pack("<7I41f", *grid, 1 + calls * 3 + case, *([t] * 40))
        tag = (0x50414952 if is_pair else 0x4C495645) if candidate else 0x53544F43
        parts.extend(
            [
                data.tobytes(),
                clock,
                scattered.tobytes(),
                struct.pack(
                    "<6I",
                    0x4A365731 if is_pair else 0x4A385731,
                    tag,
                    case,
                    2 if candidate else 0,
                    16 if is_pair else 8,
                    41,
                ),
                nonce,
            ]
        )
        if is_pair:
            # Construct the forward scatter from the original host order,
            # independently of the reader's inverse lookup.
            shifts = 1 + (np.frombuffer(nonce, dtype="u1").astype(int) + case) % 15
            out = np.empty_like(data)
            out[(dst // 16) * 16 + (dst + shifts[(dst // 16) % 32]) % 16] = data
            for i in range(32):
                parts.append(
                    out[
                        16 * i + nonce[i] % 16, (nonce[(i + 1) % 32] + case * 97) % 512
                    ].tobytes()
                )
    calls += 1
    return SimpleNamespace(stdout=b"".join(parts))


def launch(module, path, pins):
    with (
        contextlib.chdir(path),
        patch.object(module.frames, "hardware", lambda: card.copy()),
        patch.object(module.subprocess, "run", fake_launch),
    ):
        module.run(*pins)


def reject(fn, *args):
    try:
        fn(*args)
    except (ValueError, FileExistsError):
        return
    raise AssertionError("unexpected acceptance")


def get_followup(**options):
    return chain.Followup(
        **{
            "state": state,
            "study": study,
            "device": device,
            "review_id": external["review"],
            "receipt": external["mixed"],
            "bundle": bundle,
            "previous": prior,
            "worker": worker,
            "fixture": fixture,
            **options,
        }
    )


def damage_copy(which):
    dest = root / ("corrupt-" + which)
    copy = get_followup(state=dest)
    shutil.copytree(parent.root, copy.parent.root)
    damaged = copy.parent if which == "mixed" else copy
    db = damaged.memory.root / DB
    assert db.stat().st_nlink == 1 and not db.samefile(parent.memory.root / DB)
    with sqlite3.connect(db) as conn:
        assert (
            conn.execute(
                "UPDATE blobs SET data=zeroblob(length(data)) WHERE digest=?",
                (external[which],),
            ).rowcount
            == 1
        )
    reject(copy.replay, external["final"])


if stage == "parent":
    first, pins = parent.begin(bundle)
    launch(mixed.panel, bundle, pins)
    assert calls == 198
    archive = bundle / "live-y.zip"
    receipt = sha(archive.read_bytes())
    tip = parent.record(parent.capture(first, receipt), archive, bundle, prior)
    log.write_bytes(encode({"review": tip, "mixed": receipt}))
    print("SYNTHETIC J8 recorded", calls)
    sys.exit(0)

external = json.loads(log.read_bytes())
review = get_followup()
archive = worker / "live-pair.zip"
if stage == "begin":
    if scenario == "j8-loss":
        reject(review.begin)
        assert not review.root.exists() and not archive.exists() and not calls
        print("SYNTHETIC J8 veto blocked every J16 call")
        sys.exit(0)
    anchor, pins = review.begin()
    assert pins[2:4] == (external["review"], external["mixed"])
    launch(paired, worker, pins)
    assert calls == 18
    external.update(begin=anchor, pins=pins, paired=sha(archive.read_bytes()))
    log.write_bytes(encode(external))
    print("SYNTHETIC paired frames", calls)
elif stage == "record":
    reject(review.capture, external["begin"], external["mixed"])
    capture = review.capture(external["begin"], external["paired"])
    reject(review.capture, external["begin"], external["paired"])
    bad = root / "bad.zip"
    bad.write_bytes(archive.read_bytes()[:-1])
    reject(review.record, capture, bad)
    final = review.record(capture, archive)
    external.update(capture=capture, final=final)
    log.write_bytes(encode(external))
    print("SYNTHETIC receipt sealed")
elif stage == "numerical":
    # A worker with the same wrong last value on all 18 invocations. Rebuild
    # every corresponding synthetic raw frame, so the oracle alone vetoes it.
    assert scenario == "clean"
    with zipfile.ZipFile(archive) as z:
        obj = json.loads(z.read("receipt.json"))
        output = z.read("298.f32")[:-4] + struct.pack("<f", 1024.0)
    pins = external["pins"]
    host = (fixture / "298.host").read_bytes()
    session = sha(paired.encode(paired._header(card, *pins)))
    size = paired.pair.SIZE
    for step, record in zip(paired.pair._schedule(), obj["observations"], strict=True):
        nonce = paired._nonce(session, step, record["binary"])
        clocks = bytes.fromhex(record["clocks"])
        body = []
        for case in range(3):
            dst = output[case * size : (case + 1) * size]
            body.extend(
                [
                    host[case * size : (case + 1) * size],
                    clocks[case * 192 : (case + 1) * 192],
                    dst,
                    paired._witness(step[3], case, nonce, dst),
                ]
            )
        record["frame"] = sha(nonce + b"".join(body))
    new = io.BytesIO()
    with zipfile.ZipFile(new, "w") as z:
        z.writestr("298.f32", output)
        z.writestr("receipt.json", paired.encode(obj))
    data = new.getvalue()
    try:
        paired.verify(data, sha(data), worker, fixture, pins=pins, hardware=card)
    except ValueError as exc:
        assert str(exc) == "incorrect GPU result or destination", exc
    else:
        raise AssertionError("all 18 outputs agree on an incorrect final value")
    print(
        "SYNTHETIC wrong last value shared by all arms rejected by the independent oracle"
    )
elif stage == "replay":
    proof = review.replay(external["final"])
    assert proof["serving_authorized"] is proof["g2"] is False
    expected = scenario == "clean"
    assert proof["isolated_pass"] is expected
    score = proof["summary"]["fixed-pair"]
    assert score["wins"] == 17 + int(expected) and score["ties"] == int(not expected)
    last = proof["comparisons"][-1]
    if not expected:
        assert last["B"] == last["AA"] < last["A"]
    print(
        "SYNTHETIC replay", scenario, score["wins"], score["ties"], "never authorized"
    )
    reject(review.replay, external["capture"])
    reject(get_followup(device=sha(b"changed card")).replay, external["final"])
    reject(get_followup(study=sha(b"another study")).replay, external["final"])
    reject(get_followup(receipt=sha(b"other receipt")).replay, external["final"])
    if expected:
        reject(review.begin)
        damage_copy("mixed")
        damage_copy("paired")
        with zipfile.ZipFile(archive) as z:
            obj = json.loads(z.read("receipt.json"))
            device_values = z.read("298.f32")

        def relabel():
            new = io.BytesIO()
            pins = list(external["pins"])
            obj["j8_review"] = pins[2] = sha(b"relabel")
            with zipfile.ZipFile(new, "w") as z:
                z.writestr("298.f32", device_values)
                z.writestr("receipt.json", paired.encode(obj))
            body = new.getvalue()
            paired.verify(body, sha(body), worker, fixture, pins=pins, hardware=card)

        reject(relabel)
        print(
            "SYNTHETIC rejected journal damage, duplicate launch and relabeled archive"
        )
else:
    raise RuntimeError(stage)
