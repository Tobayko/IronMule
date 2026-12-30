"""A research restart must recover the observed bytes without extracting files."""

import json
import zlib

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_transcript671_pages as pages


def facts():
    files = {
        "ironmule/x.py": b"pass\n",
        "result-000.json": b"0" * pages.BOUND,
        "x.monitor": b"{}\n",
    }
    notes = {"gate.err": b"failed " + pages.LOCATIONS[0][0] + b"a.py\n"}
    return files, notes


def rewrite(raw, fn):
    index = json.loads(raw[pages.INDEX])
    fn(index)
    data = encode(index) + b"\n"
    return raw | {pages.INDEX: data}, sha(data)


def test_reopen_pinned_pages_exactly_on_boundaries(tmp_path, monkeypatch):
    entries, notes = facts()
    package, identity = pages.seal(entries, notes)
    assert package["gate.err"] == b"failed @study/a.py\n"
    assert len(json.loads(package[pages.INDEX])["parts"]) == 3
    monkeypatch.chdir(tmp_path)
    result = pages.expand(package, identity)
    assert {k: result[k] for k in entries | notes} == entries | notes and not list(
        tmp_path.iterdir()
    )
    assert pages.seal(dict(reversed(list(entries.items()))), notes) == (
        package,
        identity,
    )
    for k in (
        "../escape.py",
        "ironmule/../x.py",
        "/tmp/x.py",
        "x.key",
        "spent-a.json/other",
        "trial.monitor\n",
    ):
        with pytest.raises(ValueError):
            pages.seal({k: b"x"}, {})
    with pytest.raises(ValueError):
        pages.seal(entries, {"gate.err": b"@project/x" + notes["gate.err"]})


def test_pinned_oracle_support_is_data_and_accepts_no_other_native_sources():
    prefix = "lab/portable_gpu/dream_"
    keys = ("nibble524.hpp", "pairs493.cpp", "pipeline445.cpp", "pipeline446.cpp")
    payload = {prefix + k: b"// saved" for k in keys}
    contents, identity = pages.seal(payload, {})
    result = pages.expand(contents, identity)
    assert all(result[k] == v for k, v in payload.items())
    for name in (
        "pipeline447.cpp",
        "nibble524.cpp",
        "pairs493.hpp",
        "pipeline446.cpp.py",
    ):
        with pytest.raises(ValueError):
            pages.seal({prefix + name: b"// invalid"}, {})


def test_only_the_two_frozen_cli_probes_can_recover_the_fixed_executable():
    members, _ = facts()
    body = b'assert command=="' + pages.LOCATIONS[2][0] + b'ironmule"\n'
    notes = {k: body for k in ("cli644.py", "cli660.py")}
    payload, digest = pages.seal(members, notes)
    revived = pages.expand(payload, digest)
    for k, data in notes.items():
        assert (
            payload[k] == b'assert command=="@venv/ironmule"\n' and revived[k] == data
        )
    with pytest.raises(ValueError):
        pages.seal(members, {"cli661.py": body})


def test_even_a_rewritten_index_cannot_hide_aliases_duplicates_or_overflow():
    raw, anchor = pages.seal(*facts())
    name = pages.PAGE + "00.z"
    for broken in (
        raw | {"x.monitor": b"collision"},
        raw | {name: raw[name][:-1]},
        raw | {pages.PAGE + "99.z": b"x"},
        raw | {"gate.err": b"@study/x"},
    ):
        with pytest.raises(ValueError):
            pages.expand(broken, anchor)
    with pytest.raises(ValueError):
        pages.expand(raw, "0" * 64)
    for i, val in enumerate([False, 1, 6, "0" * 64]):
        package, root = rewrite(
            raw,
            lambda book, i=i, val=val: book["members"]["ironmule/x.py"].__setitem__(
                i, val
            ),
        )
        with pytest.raises(ValueError):
            pages.expand(package, root)
    for body in (
        raw[name] + zlib.compress(b"another page"),
        zlib.compress(b"x" * (pages.BOUND + 1)),
        zlib.compress(b"pass\ntrailer"),
    ):
        size = len(zlib.decompress(body))
        changed = raw | {name: body}
        package, root = rewrite(
            changed,
            lambda book, size=size, body=body: book["parts"].__setitem__(
                0, [name, size, sha(body)]
            ),
        )
        with pytest.raises(ValueError):
            pages.expand(package, root)
    original = raw[pages.INDEX]
    bad = b'{"version":"earlier",' + original[1:]
    with pytest.raises(ValueError):
        pages.expand(raw | {pages.INDEX: bad}, sha(bad))
