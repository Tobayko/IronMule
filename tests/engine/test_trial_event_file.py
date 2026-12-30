"""Lose a real writer process with and without a durable completion record."""

import json
import multiprocessing
import os

import pytest

from ironmule import trial_event_file as events
from ironmule._experience_store import encode, sha

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX verification journal")


def _writer(folder, when):
    try:
        with events.create(folder, "run.jsonl") as log:
            if when == 0:
                os._exit(79)
            log.append({"opening": 1})
            log.append({"dispatch": "x"})
            if when == 1:
                os._exit(79)
            log.append({"reply": "v"})
            if when == 2:
                os._exit(79)
            log.seal("seal.json", {"trace": sha(log.transcript())})
            os._exit(79)
    except FileExistsError:
        os._exit(83)


def test_lost_process_cannot_reopen_or_complete_a_partial_record(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    for when in range(4):
        folder = tmp_path / str(when)
        folder.mkdir(mode=0o700)
        for expected in (79, 83):
            p = ctx.Process(target=_writer, args=(folder, when))
            p.start()
            try:
                p.join(15)
                assert p.exitcode == expected
            finally:
                if p.is_alive():
                    p.terminate()
                    p.join(5)
                p.close()
        raw = (folder / "run.jsonl").read_bytes()
        assert len(raw.splitlines()) == (0, 2, 3, 3)[when]
        if when == 3:
            assert json.loads((folder / "seal.json").read_bytes()) == {
                "trace": sha(raw)
            }
        else:
            assert not (folder / "seal.json").exists()


def test_writer_detects_changed_bytes_even_with_an_equal_length_and_a_new_seal(
    tmp_path,
):
    with events.create(tmp_path, "first") as log:
        log.append({"i": 0})
        with pytest.raises(ValueError):
            log.seal("bad", {"trace": sha(b"wrong")})
        assert not (tmp_path / "bad").exists()
        (tmp_path / "first").write_bytes(encode({"i": 1}) + b"\n")
        with pytest.raises(ValueError):
            log.append({"i": 2})
        with pytest.raises(ValueError):
            log.transcript()
    with events.create(tmp_path, "second") as log:
        log.append({"i": 1})
        marker = {"trace": sha(log.transcript())}
        log.seal("verified", marker)
        with pytest.raises(ValueError):
            log.seal("after", marker)
        with pytest.raises(ValueError):
            log.append({"i": 3})


def test_refuse_aliases_foreign_paths_and_oversize_event(tmp_path):
    for name in ("/absolute", "../outside", "a/b", "..", "", True):
        with pytest.raises(ValueError), events.create(tmp_path, name):
            pytest.fail("unscoped file")
    with events.create(tmp_path, "log") as log:
        with pytest.raises(ValueError):
            log.append({"s": "a" * events.MAX_RECORD})
        log.append({"i": 0})
        os.link(tmp_path / "log", tmp_path / "other")
        with pytest.raises(ValueError):
            log.transcript()
    (tmp_path / "alias").symlink_to(tmp_path / "log")
    with pytest.raises(FileExistsError), events.create(tmp_path, "alias"):
        pytest.fail("followed symlink")
