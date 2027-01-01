"""An archived numeric result must resolve to the original source bytes."""

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import recurrent_history as history


def test_source_recovery_rejects_reordering_aliasing_and_tampering():
    now = b"a\nb\nc\nd\n"
    old = b"start\nb\nend\n"
    edits = [(0, 1, "start\n"), (2, 4, "end\n")]
    digest = sha(old)
    assert history.recover(now, edits, digest) == old
    for bad in (edits[::-1], [(False, 1, "start\n"), edits[1]], [(0, 1, "start\n"), (0, 4, "b\nend\n")],
                [edits[0], (2, 4, "edited\n")], [(0, 5, old.decode())]):
        with pytest.raises(ValueError):
            history.recover(now, bad, digest)
    with pytest.raises(ValueError):
        history.recover(now.replace(b"b", b"x"), edits, digest)
