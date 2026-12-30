"""No clock or dispatch failure may publish an incomplete route receipt."""

from contextlib import contextmanager

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_collect207 as collector


@pytest.mark.parametrize("fault", ["begin", "marker", "run", "sync", "close", "empty"])
def test_failed_capture_never_exports_and_closes_once_if_armed(fault):
    actions = []
    key = sha(b"load")

    def begin(n, j, short, nonce):
        assert (n, j, short, nonce.raw.hex()) == (110, 8, 2, key)
        actions.append("begin")
        return int(fault != "begin")

    def end(buf, length):
        actions.append("end")
        assert len(buf.raw) == length * 4
        return int(fault != "close")

    def run():
        actions.append("run")
        if fault == "run":
            raise RuntimeError("run")

    def sync():
        actions.append("sync")
        if fault == "sync" and len(actions) > 1:
            raise RuntimeError("sync")

    class Driver:
        @contextmanager
        def marker(self, title):
            assert title == collector.reader.PREFIX + key
            actions.append("open")
            if fault == "marker":
                raise RuntimeError("marker")
            try:
                yield
            finally:
                actions.append("exit")

        def export(self):
            pytest.fail("export after error")

    errors = {
        "begin": "busy",
        "marker": "marker",
        "run": "run",
        "sync": "sync",
        "close": "failed observer close",
        "empty": "producer identity",
    }
    with pytest.raises((ValueError, RuntimeError), match=errors[fault]):
        collector.collect("B", key, 110, 8, 2, (begin, end), Driver(), run, sync)
    expected = ["sync", "begin"]
    if fault != "begin":
        expected.append("open")
        if fault != "marker":
            expected.extend(["run", "sync", "exit"])
        expected.append("end")
    assert actions == expected


def test_unarmed_does_not_allocate_and_rejects_an_inverted_clock():
    class Driver:
        @contextmanager
        def marker(self, _):
            yield

        def export(self):
            return b"trace"

    with pytest.raises(ValueError, match="invalid recorder or clock"):
        collector.collect(
            "AA",
            sha(b"load"),
            110,
            8,
            2,
            None,
            Driver(),
            lambda: bytes(collector.check.VOCAB * 8),
            lambda: None,
            iter([1, 4, 2, 6]).__next__,
        )
