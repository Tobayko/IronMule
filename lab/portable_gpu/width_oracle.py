"""Isolated CUDA replay of the frozen eight-row probe. No serving or G2 authority."""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

from ironmule._experience_store import DIGEST, encode, sha

from .generation_bundle import _read

_PINS = {
    "candidate.cu": "f8e445666ba601bb359b333f472508b8d8e34d086e57ae4f8033bc18ce520f60",
    "control.cu": "08830cc3658fe981a0103546ec413274f24749680e15afa469d6a0f520e1e77e",
    "proposal.json": "1f7a72074807a53be9aa8165628d5c4d8a4fae8625207d214e739797da6aa479",
}
_PROTOCOL = "width-oracle.v1"
_LIMIT = 64 << 10
_WIDTHS = (1, 2, 4, 8, 16)
_ORDERS = (("A", "B", "AA"), ("B", "A", "AA"))


def _proposal(proposal):
    if (type(proposal) is not dict or sha(encode(proposal) + b"\n") != _PINS["proposal.json"]
            or proposal.get("sources") != {k: _PINS[f"{k}.cu"] for k in ("control", "candidate")}):
        raise ValueError("unrecognized width proposal")


def _sources(directory):
    files = {name: _read(Path(directory) / name, _LIMIT) for name in _PINS}
    if {name: sha(raw) for name, raw in files.items()} != _PINS:
        raise ValueError("unrecognized width probe files")
    proposal = json.loads(files.pop("proposal.json"))
    _proposal(proposal)
    return proposal, {Path(name).stem: raw for name, raw in files.items()}


def _keys(obj, keys):
    if type(obj) is not dict or obj.keys() != set(keys):
        raise ValueError("unexpected evidence fields")


def _sequence(items, length):
    if type(items) is not list or len(items) != length:
        raise ValueError("incomplete width experiment")
    return items


def _digest(value):
    return type(value) is str and DIGEST.fullmatch(value)


def _device(device):
    _keys(device, ("gpu", "cc", "arch", "device_sha256", "driver", "cpu", "vram_mib"))
    if (device["gpu"] != "NVIDIA RTX A6000" or device["cc"] != "8.6" or device["arch"] != "x86_64"
            or not _digest(device["device_sha256"]) or type(device["driver"]) is not str
            or not re.fullmatch(r"[0-9]{3}(?:\.[0-9]{1,3}){1,2}", device["driver"])
            or type(device["cpu"]) is not str or not device["cpu"].strip()
            or len(device["cpu"]) > 256 or not device["cpu"].isprintable()
            or type(device["vram_mib"]) is not int or not 44000 <= device["vram_mib"] <= 49152):
        raise ValueError("expected an anonymized RTX A6000 SM86 identity")


def _summarize(raw):
    """Independently replay both control orders, including all diagnostic widths."""
    _keys(raw, ("protocol", "proposal", "hardware", "binary", "oracle", "periods"))
    if raw["protocol"] != _PROTOCOL:
        raise ValueError("unexpected protocol")
    _proposal(raw["proposal"])
    _device(raw["hardware"])
    _keys(raw["binary"], ("control", "candidate"))
    hashes = raw["binary"].values()
    if not all(map(_digest, hashes)) or len(set(hashes)) != 2:
        raise ValueError("invalid binary identities")
    # Each unit checks six lengths, rows 1..16 and three nonfinite batches per shape.
    wanted = {"matched": 816, "rejected_batches": 288}
    if encode(raw["oracle"]) != encode({"control": wanted, "candidate": wanted}):
        raise ValueError("incomplete CUDA correctness evidence")
    gains, comparisons = [], []
    for period, order in zip(_sequence(raw["periods"], 2), _ORDERS, strict=True):
        rows = []
        for record, width in zip(_sequence(period, len(_WIDTHS)), _WIDTHS, strict=True):
            _keys(record, ("rows", "arms"))
            if type(record["rows"]) is not int or record["rows"] != width:
                raise ValueError("incorrect width")
            medians = {}
            for arm, name in zip(_sequence(record["arms"], 3), order, strict=True):
                _keys(arm, ("name", "microseconds"))
                samples = _sequence(arm["microseconds"], 41)
                if (arm["name"] != name or any(type(t) not in (int, float) or not 0 < t < 1e9 for t in samples)):
                    raise ValueError("invalid order or timing")
                medians[name] = median(samples)
            gain = 1 - medians["B"] / min(medians["A"], medians["AA"])
            rows.append({"rows": width, "median_us": medians, "relative_gain": gain})
            if width == 8:
                gains.append(gain)
        comparisons.append(rows)
    return {"approved": all(g > 0 for g in gains), "gains": gains, "comparisons": comparisons,
            "scope": "exploratory-probe-only", "serving_authorized": False, "performance_evidence": False}


def verify(data, *, hardware=None):
    """CPU-only consistency check. Bind to a separate study's device when provided."""
    if type(data) is not dict or len(encode(data)) >= _LIMIT:
        raise ValueError("invalid width evidence")
    raw = data.copy()
    summary = raw.pop("summary", None)
    if raw.pop("evidence_sha256", None) != sha(encode(raw)):
        raise ValueError("changed width evidence")
    expected = _summarize(raw)
    if hardware is not None and encode(raw["hardware"]) != encode(hardware):
        raise ValueError("width experiment hardware mismatch")
    if encode(expected) != encode(summary):
        raise ValueError("changed width summary")
    return expected


def read(path, *, hardware=None):
    payload = _read(Path(path), _LIMIT)
    data = json.loads(payload)
    if encode(data) + b"\n" != payload:
        raise ValueError("noncanonical width evidence")
    return verify(data, hardware=hardware)


def _child(directory):
    # Only the disposable process may compile or load the two pinned CUDA units.
    from . import cuda_dream, synthesis_lab

    proposal, sources = _sources(directory)
    device = cuda_dream._hardware()
    _device(device)
    result = synthesis_lab._experiment(Path.cwd(), sources)
    if result["hardware"] != device or cuda_dream._hardware() != device:
        raise ValueError("device changed during experiment")
    raw = {"protocol": _PROTOCOL, "proposal": proposal, **result}
    Path("raw.json").write_bytes(encode(raw))


def _isolated(directory):
    env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES") if k in os.environ}
    command = [sys.executable, "-B", "-c",
               "import sys; from lab.portable_gpu.width_oracle import _child; _child(sys.argv[1])",
               str(Path(directory).absolute())]
    with tempfile.TemporaryDirectory() as work:
        env.update(HOME=work, TMPDIR=work, PYTHONPATH=str(Path(__file__).resolve().parents[2]),
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        with subprocess.Popen(command, cwd=work, env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, start_new_session=True) as proc:
            try:
                status = proc.wait(timeout=360)
            except BaseException:
                # A timed-out compiler and its descendants must not outlive the worker.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                raise
            if status:
                raise subprocess.CalledProcessError(status, command)
        return json.loads(_read(Path(work) / "raw.json", _LIMIT))


def run(directory, output):
    output = Path(output)
    if os.path.lexists(output):
        raise FileExistsError(output)
    _sources(directory)
    raw = _isolated(directory)
    data = {**raw, "evidence_sha256": sha(encode(raw)), "summary": _summarize(raw)}
    summary = verify(data)
    # Publish only complete evidence. Never overwrite a previous experiment.
    with tempfile.NamedTemporaryFile(dir=output.parent) as tmp:
        tmp.write(encode(data) + b"\n")
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(encode(run(args.directory, args.output)).decode())


if __name__ == "__main__":
    main()
