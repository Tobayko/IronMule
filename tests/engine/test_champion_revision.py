"""Exercise restoration and actual subprocess exits at the champion swap boundary."""
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
from test_champion_store import BASE, _row

from ironmule.experience import Memory
from lab.portable_gpu import champion_store as champions
from lab.portable_gpu import reduction_session


def test_a_prior_pointer_alone_cannot_hide_a_promotion_or_a_veto(tmp_path):
    memory = Memory(tmp_path / "memory")
    state = champions.load(memory, BASE)
    pointer = champions._location(memory, BASE)
    receipt = champions._receipt(pointer)
    for decision in ("passed", "veto", "error", "passed"):
        previous = pointer.read_bytes(), receipt.read_bytes()
        state = champions.commit(memory, BASE, state, _row(memory, state, decision))
        current = pointer.read_bytes(), receipt.read_bytes()
        for index, path in enumerate((pointer, receipt)):
            path.write_bytes(previous[index])
            with pytest.raises(ValueError, match="stale champion"):
                champions.load(Memory(memory.root), BASE)
            with pytest.raises(ValueError, match="stale champion"):
                champions.commit(memory, BASE, state, state.event)
            assert path.read_bytes() == previous[index]
            path.write_bytes(current[index])
        assert champions.load(memory, BASE) == state
    assert state.revision == 4 and state.generation == 2


@pytest.mark.parametrize("damage", ["missing", "changed", "device", "mode", "duplicate", "old_origin"])
def test_confirmation_must_be_private_authentic_and_local(tmp_path, damage):
    memory = Memory(tmp_path / "memory")
    state = champions.load(memory, BASE)
    pointer = champions._location(memory, BASE)
    receipt = champions._receipt(pointer)
    empty = pointer.read_bytes()
    champions.commit(memory, BASE, state, _row(memory, state, "passed"))
    raw = receipt.read_bytes()
    if damage in ("missing", "old_origin"):
        receipt.unlink()
        if damage == "old_origin":
            pointer.write_bytes(empty)
    elif damage == "mode":
        receipt.chmod(0o644)
    elif damage == "device":
        other = {**BASE, "device": "other"}
        assert champions.load(memory, other) == champions.State()
        receipt.write_bytes(champions._receipt(champions._location(memory, other)).read_bytes())
    elif damage == "duplicate":
        receipt.write_bytes(b'{"pending":null,' + raw[1:])
    else:
        receipt.write_bytes(raw.replace(b'"pending":null', b'"pending":"' + b'0'*64 + b'"'))
    with pytest.raises(ValueError, match="champion"):
        champions.load(Memory(memory.root), BASE)
    if damage in ("missing", "old_origin"):
        assert not receipt.exists()


_CRASH = """
from pathlib import Path
import json, os, sys
from ironmule.experience import Memory
from lab.portable_gpu import champion_store as c
root, base, prior, event, stop = sys.argv[1:]
m = Memory(Path(root))
write = c._atomic
written = []
def boundary(path, value):
    write(path, value)
    written.append(path.suffix)
    assert written == [".revision", ".json", ".revision"][:len(written)]
    if len(written) == int(stop):
        os._exit(80 + int(stop))
c._atomic = boundary
c.commit(m, json.loads(base), c.State(**json.loads(prior)), event)
"""


@pytest.mark.parametrize("decision", ["passed", "veto", "withdrawn"])
@pytest.mark.parametrize("boundary", [1, 2, 3])
def test_abrupt_exit_converges_to_the_durable_pointer(tmp_path, decision, boundary):
    memory = Memory(tmp_path / "memory")
    origin = champions.load(memory, BASE)
    prior = champions.commit(memory, BASE, origin, _row(memory, origin, "passed"))
    pointer = champions._location(memory, BASE)
    before = pointer.read_bytes()
    if decision == "withdrawn":
        reduction_session._seal(memory, BASE, None, write=True, revoke=prior.active)
        event = _row(memory, prior, decision, generation=0, active=None)
        expected = champions.State(0, event, None, prior.revision + 1)
    else:
        event = _row(memory, prior, decision)
        expected = champions.State(2 if decision == "passed" else 1, event,
                                   event if decision == "passed" else prior.active, prior.revision + 1)
    root = Path(__file__).resolve().parents[2]
    child = subprocess.run([sys.executable, "-c", _CRASH, str(memory.root), json.dumps(BASE),
                            json.dumps(asdict(prior)), event, str(boundary)],
                           env={"PATH": os.defpath, "PYTHONPATH": str(root), "PYTHONDONTWRITEBYTECODE": "1"},
                           cwd=tmp_path, check=False, timeout=15)
    assert child.returncode == 80 + boundary
    reopened = Memory(memory.root)
    if boundary == 1 and decision == "withdrawn":
        # An already sealed withdrawal must never serve its old worker,
        # even though the atomic pointer swap has not happened yet.
        with pytest.raises(ValueError, match="withdrawn"):
            champions.load(reopened, BASE)
        assert champions.commit(reopened, BASE, prior, event) == expected
    elif boundary == 1:
        assert champions.load(reopened, BASE) == prior
        assert pointer.read_bytes() == before
        assert champions.commit(reopened, BASE, prior, event) == expected
    assert champions.load(reopened, BASE) == expected
    assert json.loads(champions._receipt(pointer).read_bytes())["pending"] is None
    assert champions.load(Memory(memory.root), BASE) == expected
    assert len(list(reopened.entries())) == 2
    with pytest.raises(ValueError, match="stale"):
        champions.commit(reopened, BASE, prior, event)
    pointer.write_bytes(before)
    with pytest.raises(ValueError, match="stale"):
        champions.load(reopened, BASE)
