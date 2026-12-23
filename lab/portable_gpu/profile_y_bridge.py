"""Bind a supervised device transport to both isolated MMQ screens.

The caller supplies the study digest from the lease, the transport with
its own timeouts and an independent durable checkpoint callback. There
is no provider client or service launch here. Replay needs no transport.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import tarfile
import zipfile
from pathlib import Path

from ironmule._experience_store import DIGEST, encode, sha

from . import profile_mmq, profile_trial
from . import profile_pair_panel as pair
from . import profile_y_panel as panel
from .profile_y_session import PIN, Review

PAIR_READER = "78a50de6dcab88279a0bf6b4ba1f03ff85af48f7485f4d545a371ae476fd952b"
LIMIT = 32 << 20


def _need(value, reason):
    if not value:
        raise ValueError(f"unverified screen ({reason})")


def _digest(value):
    _need(
        type(value) is str and DIGEST.fullmatch(value) and value != "0" * 64, "digest"
    )
    return value


def _pair_reader():
    """Use the existing J16 worker with JIT off and one extra binding in its receipt."""
    base = panel.frames.checked(Path(pair.__file__), PAIR_READER).decode()
    once = profile_mmq._once
    text = once(
        base,
        'CUDA_CACHE_DISABLE="1"',
        'CUDA_CACHE_DISABLE="1", CUDA_DISABLE_PTX_JIT="1", CUDA_DISABLE_JIT="1"',
    )
    text = once(
        text,
        'receipt = {"build_sha256": pin,',
        'receipt = {"j8_session": sys.argv[2], "build_sha256": pin,',
    )
    text = once(text, "if len(sys.argv) != 2:", "if len(sys.argv) != 4:")
    text = once(
        text,
        "    card = frames.hardware()",
        '    card = frames.hardware()\n    frames.require(card["device_sha256"] == sys.argv[3], "changed J16 device")',
    )
    return text.encode()


def package(bundle, paired):
    """Make a deterministic device-only payload. No host memory, secrets or service code."""
    profile_trial.prefix_sources()
    spec = panel._spec(bundle)
    manifest = panel.frames.checked(bundle / "panel.json", PIN)
    _need(manifest == panel._files(bundle, spec), "manifest")
    contents = {}
    pins = json.loads(manifest)["files"]
    for name, pin in {
        **pins,
        "panel.json": PIN,
        "compile-only.json": panel.BUILD,
    }.items():
        contents["screening/" + name] = panel.frames.checked(bundle / name, pin)
    j16, data = pair._inputs(paired, profile_trial.PAIR_BUILD)
    pair._host(paired)
    contents["pair/298.bin"] = data
    contents["pair/panel.json"] = panel.frames.checked(
        paired / "panel.json", profile_trial.PAIR_BUILD
    )
    contents["pair/profile_pair_panel.py"] = _pair_reader()
    contents["pair/profile_panel_worker.py"] = contents[
        "screening/profile_panel_worker.py"
    ]
    for arm in pair.ARMS:
        contents["pair/" + arm] = panel.frames.checked(
            paired / arm, j16["arms"][arm]["binary"]
        )
    contents["inventory.txt"] = "".join(
        f"{sha(raw)}  {name}\n" for name, raw in sorted(contents.items())
    ).encode()
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, raw in sorted(contents.items()):
            meta = tarfile.TarInfo(name)
            meta.size = len(raw)
            meta.mode = (
                0o500 if name.split("/")[-1] in (*panel.ARMS, *pair.ARMS) else 0o400
            )
            tar.addfile(meta, io.BytesIO(raw))
    payload = gzip.compress(output.getvalue(), compresslevel=6, mtime=0)
    _need(0 < len(payload) < 4_000_000, "upload limit")
    return payload


def _save(root, name, raw):
    """Create once, including on failure. Never resume by submitting another job."""
    with (root / name).open("xb") as target:
        _need(target.write(raw) == len(raw), "short write")
        target.flush()
        os.fsync(target.fileno())
    fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _path(root, study):
    base = Path(root).absolute()
    path = base / _digest(study)
    _need(path.resolve() == path, "unsafe observation directory")
    return path


def _advance(root, checkpoint, stage, **data):
    raw = encode({"stage": stage, "study": root.name, **data})
    _save(root, stage + ".json", raw)
    digest = sha(raw)
    _need(checkpoint(stage, digest) == digest, "missing supervisor acknowledgement")
    return digest


def _read(root, stage, anchor):
    raw = panel.frames.checked(root / (stage + ".json"), _digest(anchor))
    data = json.loads(raw)
    _need(
        encode(data) == raw and data["stage"] == stage and data["study"] == root.name,
        "checkpoint",
    )
    return data


def _passed(result, mode, count):
    _need(result["g2"] is result["serving_authorized"] is False, "serving authority")
    score = result if mode == panel.MODE else result["summary"][mode]
    cells = result["comparisons"]
    rows = panel.ROWS if mode == panel.MODE else (298,)
    expected = [
        (n, b, o, i)
        for n in rows
        for b in range(3)
        for o in panel.ORDERS
        for i in range(3)
    ]
    _need(len(cells) == count == len(expected), "incomplete cells")
    gains = []
    for cell, key in zip(cells, expected, strict=True):
        _need(
            encode([cell[k] for k in ("rows", "block", "order", "case")])
            == encode(key),
            "unexpected order",
        )
        a, b, aa = (cell[k] for k in ("A", "B", "AA"))
        _need(
            all(type(t) in (float, int) and 0 < t < 1e9 for t in (a, b, aa)),
            "event time",
        )
        gains.append(1 - b / min(a, aa))
        _need(encode(gains[-1]) == encode(cell["gain"]), "control median")
    recomputed = [
        sum(g > 0 for g in gains),
        gains.count(0),
        sum(g < 0 for g in gains),
        min(gains),
    ]
    _need(
        encode([score[k] for k in ("wins", "ties", "losses", "worst")])
        == encode(recomputed),
        "summary",
    )
    good = min(gains) > 0
    _need(result["isolated_pick"] == (mode if good else None), "inconsistent verdict")
    return good


def _j16(path, digest, paired, binding, hardware):
    _need(
        path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= LIMIT,
        "pair length",
    )
    proof = pair.verify(path, digest, paired, spec_digest=profile_trial.PAIR_BUILD)
    _need(
        proof["hardware"] == hardware and proof["receipt"] == digest,
        "different J16 hardware or archive",
    )
    with zipfile.ZipFile(path) as archive:
        raw = archive.read("receipt.json")
    obj = json.loads(raw)
    _need(
        raw == json.dumps(obj, sort_keys=True, allow_nan=False).encode()
        and obj["j8_session"] == binding
        and sha(path.read_bytes()) == digest,
        "foreign J16 session",
    )
    # The existing scorer uses the integer 298 as a dictionary key. Keep
    # only the single checked grid, so canonical encoding never coerces keys.
    _need(
        set(proof["comparisons"]) == {298}
        and set(proof["comparisons"][298]) == {pair.MODE},
        "J16 grid",
    )
    return {**proof, "comparisons": proof["comparisons"][298][pair.MODE]}


def _verdict(root, tip, j8, j16=None):
    ready = _passed(j8, panel.MODE, 198)
    _need(ready == (j16 is not None), "missing or unexpected J16")
    return {
        "study": root.name,
        "tip": tip,
        "hardware": j8["hardware"],
        "j8": j8["receipt"],
        "j16": j16["receipt"] if ready else None,
        "isolated_pass": ready and _passed(j16, pair.MODE, 18),
        "serving_authorized": False,
        "g2": False,
    }


def _check_transfer(path, digest):
    """The supervisor retains a second copy, independent of the private journal."""
    _need(
        not path.is_symlink()
        and path.is_file()
        and 0 < path.stat().st_size <= LIMIT
        and sha(path.read_bytes()) == digest,
        "changed transfer archive",
    )


def _receive(raw, stage, root, digest):
    _need(
        type(raw) is bytes and 0 < len(raw) <= LIMIT and sha(raw) == digest,
        "transfer changed",
    )
    name = stage + ".zip"
    _save(root, name, raw)
    _check_transfer(root / name, digest)
    return root / name


def screen(link, *, study, state, observations, bundle, previous, paired, checkpoint):
    """One fresh attempt. Submit exactly once per stage. Vetoes are replayable."""
    root = _path(observations, study)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    payload = package(bundle, paired)
    device = _digest(link.prepare(payload))
    with link.journal("begin"):
        review = Review(state, study=study, device=device)
        begin, arguments = review.begin(bundle)
        opened = _advance(
            root, checkpoint, "begin", device=device, begin=begin, package=sha(payload)
        )
    digest = _digest(link.start("panel", arguments))
    with link.journal("capture"):
        capture = review.capture(begin, digest)
        captured = _advance(
            root, checkpoint, "capture", prior=opened, capture=capture, receipt=digest
        )
    raw = link.download("panel")
    with link.grade("panel"):
        archive = _receive(raw, "panel", root, digest)
        del raw
        key = review.record(capture, archive, bundle, previous)
        tip = _advance(root, checkpoint, "review", prior=captured, review=key)
        j8 = review.replay(key, bundle, previous)
        _need(j8["receipt"] == digest, "different J8 archive")
        if not _passed(j8, panel.MODE, 198):
            return _verdict(root, tip, j8)
        link.allow_pair(tip)
    # The J8 anchor covers the unique challenge, program, lease, device and receipt.
    receipt = _digest(link.start("pair", (profile_trial.PAIR_BUILD, tip, device)))
    _need(receipt != digest, "reused J8 archive")
    with link.journal("pair"):
        captured = _advance(root, checkpoint, "pair", prior=tip, receipt=receipt)
    raw = link.download("pair")
    with link.grade("pair"):
        archive = _receive(raw, "pair", root, receipt)
        del raw
        j16 = _j16(archive, receipt, paired, tip, j8["hardware"])
        _passed(j16, pair.MODE, 18)
        final = _advance(
            root, checkpoint, "complete", prior=captured, report=sha(encode(j16))
        )
        return _verdict(root, final, j8, j16)


def replay(tip, *, study, state, observations, bundle, previous, paired):
    """Walk only from the independent supervisor's final anchor, never the latest file."""
    root = _path(observations, study)
    j16 = None
    pair_record = None
    head = tip
    if os.path.lexists(root / "complete.json"):
        complete = _read(root, "complete", tip)
        pair_record = _read(root, "pair", complete["prior"])
        head = pair_record["prior"]
    else:
        _need(
            not any(os.path.lexists(root / name) for name in ("pair.json", "pair.zip")),
            "incomplete pair",
        )
    reviewed = _read(root, "review", head)
    captured = _read(root, "capture", reviewed["prior"])
    start = _read(root, "begin", captured["prior"])
    _need(sha(package(bundle, paired)) == start["package"], "changed payload")
    _check_transfer(root / "panel.zip", captured["receipt"])
    review = Review(state, study=study, device=start["device"])
    j8 = review.replay(reviewed["review"], bundle, previous)
    ids = [row["id"] for row in review.memory.entries()]
    _need(
        ids == [start["begin"], captured["capture"], reviewed["review"]]
        and j8["receipt"] == captured["receipt"],
        "supervisor chain",
    )
    if pair_record is not None:
        _need(_passed(j8, panel.MODE, 198), "pair after veto")
        _check_transfer(root / "pair.zip", pair_record["receipt"])
        j16 = _j16(
            root / "pair.zip", pair_record["receipt"], paired, head, j8["hardware"]
        )
        _need(sha(encode(j16)) == complete["report"], "J16 replay")
    return _verdict(root, tip, j8, j16)
