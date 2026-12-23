"""Refuse ambiguous ELF inventories without caching native identity checks."""

from __future__ import annotations

import subprocess

import pytest
from test_generation_build import native  # noqa: F401

from lab.portable_gpu import generation_build as images


def test_freeze_and_each_subsequent_verification_read_all_files_once(
    tmp_path,
    native,  # noqa: F811
    monkeypatch,
):
    build, binary, *_ = native
    hashes = binary()
    calls = []
    run = subprocess.check_output

    def record(args, **kw):
        assert args == ["readelf", "-d", "--", *sorted(hashes)]
        assert kw["timeout"] == 15 and kw["env"]["LC_ALL"] == "C"
        calls.append(kw["cwd"])
        return run(args, **kw)

    monkeypatch.setattr(subprocess, "check_output", record)
    frozen = images.freeze(tmp_path / "state", build, hashes)
    assert calls and all(p.name == "bin" for p in calls)
    calls.clear()
    directory = frozen / "bin"
    for _ in range(3):
        assert images._verified(frozen, hashes) == directory
    assert calls == [directory] * 3
    target = directory / "libggml-base.so"
    target.chmod(0o600)
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(ValueError, match="frozen native binary changed"):
        images._verified(frozen, hashes)
    assert calls == [directory] * 3


def test_single_file_output_has_no_label_and_same_policy(tmp_path, native):  # noqa: F811
    build, *_ = native
    sections = images._dynamic_sections(build / "bin", ["libggml-base.so"])
    assert len(sections) == 1
    assert images._dynamic(sections[0])[0] == "libggml-base.so.1"
    for invalid in [[], ["libggml-base.so"] * 2, ["libggml-base.so", "../libllama.so"]]:
        with pytest.raises(ValueError, match="inventory"):
            images._dynamic_sections(tmp_path, invalid)


@pytest.mark.parametrize(
    "damage",
    [
        "empty",
        "reversed",
        "duplicated",
        "absent",
        "wrong",
        "injected",
        "no_tag",
        "two_tags",
        "path",
        "missing",
        "rpath",
        "truncated",
        "bracket",
        "cross",
    ],
)
def test_untrusted_elves_cannot_borrow_a_neighbours_identity(
    tmp_path, monkeypatch, damage
):
    libs = ["libggml-base.so", "libllama.so"]

    def section(name):
        return (
            f"File: {name}\n 0x000000000000000e (SONAME) Library soname: [{name}.1]\n"
        )

    a, b = map(section, libs)
    line = " 0x0000000000000001 (NEEDED) Shared library: [libggml-base.so.1]\n"
    good = a + b + line
    listings = {
        "empty": "",
        "reversed": b + a,
        "duplicated": a + b + b,
        "absent": a,
        "wrong": a + b.replace("File: libllama", "File: libother"),
        "injected": line + good,
        "no_tag": a + b.splitlines()[0] + "\n",
        "two_tags": a + b + b.splitlines()[1] + "\n",
        "path": good + line.replace("libggml-base", "/tmp/libggml-base"),
        "missing": good + line.replace("libggml-base", "libggml-missing"),
        "rpath": good + line.replace("(NEEDED)", "(RPATH)"),
        "truncated": good + line.split("[")[0],
        "bracket": good + line.replace("]", "].evil]"),
        "cross": a + b.replace("libllama.so.1", "libggml-base.so.1"),
    }
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: good)
    assert images._aliases(tmp_path, libs) == {k + ".1": k for k in libs}
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: listings[damage])
    with pytest.raises(ValueError):
        images._aliases(tmp_path, libs)
