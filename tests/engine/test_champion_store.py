import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from ironmule.experience import Memory
from lab.portable_gpu import champion_store as champions
from lab.portable_gpu import reduction_session


BASE = {"model": "qwen35", "native": "0.3.38"}


def _row(memory, state, status, *, generation=None, active=..., deps=(), base=BASE, **extra):
    if generation is None:
        generation = state.generation + int(status == "passed")
    row = {"parent": state.active, "status": status, "generation": generation, **extra}
    if status != "passed":
        row["active"] = state.active if active is ... else active
    dependencies = list(dict.fromkeys(key for key in (state.event, state.active, *deps) if key is not None))
    return memory.append(champions.DECISION, base, row, dependencies=dependencies)


def test_lifecycle_and_rollback_preserve_independent_monotonic_revision(tmp_path):
    memory = Memory(tmp_path / "memory")
    origin = champions.load(memory, BASE)
    assert origin == champions.State()
    first = _row(memory, origin, "passed")
    state = champions.commit(memory, BASE, origin, first)
    veto = _row(memory, state, "veto")
    state = champions.commit(memory, BASE, state, veto)
    second = _row(memory, state, "passed")
    state = champions.commit(memory, BASE, state, second)
    assert state == champions.State(generation=2, event=second, active=second, revision=3)
    assert champions.load(Memory(memory.root), BASE) == state

    rollback = _row(memory, state, "withdrawn", generation=1, active=first, deps=[first])
    state = champions.commit(memory, BASE, state, rollback)
    assert state == champions.State(generation=1, event=rollback, active=first, revision=4)
    rollback = _row(memory, state, "withdrawn", generation=0, active=None)
    state = champions.commit(memory, BASE, state, rollback)
    assert state == champions.State(generation=0, event=rollback, active=None, revision=5)
    assert champions.load(memory, BASE) == state


def test_concurrent_proposals_cannot_both_commit_against_a_stale_state(tmp_path):
    memory = Memory(tmp_path / "memory")
    origin = champions.load(memory, BASE)
    keys = [_row(memory, origin, "passed", proposal=i) for i in range(2)]

    def commit(event):
        try:
            return champions.commit(memory, BASE, origin, event)
        except ValueError as exc:
            assert "stale" in str(exc)
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [state for state in pool.map(commit, keys) if state is not None]
    assert results == [champions.load(memory, BASE)]
    other = next(key for key in keys if key != results[0].event)
    with pytest.raises(ValueError, match="does not follow"):
        champions.commit(memory, BASE, results[0], other)


def test_old_backup_cannot_resurrect_a_different_champion(tmp_path):
    memory = Memory(tmp_path / "memory")
    origin = champions.load(memory, BASE)
    promoted = champions.commit(memory, BASE, origin, _row(memory, origin, "passed"))
    backup = memory.backup(tmp_path / "old.json")
    rollback = _row(memory, promoted, "withdrawn", generation=0, active=None)
    champions.commit(memory, BASE, promoted, rollback)

    memory.restore(backup)
    with pytest.raises(ValueError, match="missing"):
        champions.load(memory, BASE)


def test_import_and_missing_local_pointer_cannot_authorize_a_decision(tmp_path):
    first_memory = Memory(tmp_path / "first")
    origin = champions.load(first_memory, BASE)
    event = _row(first_memory, origin, "passed")
    export = first_memory.export(tmp_path / "bundle.json")
    second_memory = Memory(tmp_path / "second")
    second_memory.import_file(export)
    assert champions.load(second_memory, BASE) == origin
    with pytest.raises(ValueError, match="imported"):
        champions.commit(second_memory, BASE, origin, event)

    champions._location(first_memory, BASE).unlink()
    with pytest.raises(ValueError, match="missing authenticated"):
        champions.load(first_memory, BASE)


@pytest.mark.parametrize("damage", ["tag", "symlink", "key"])
def test_corrupt_authentication_fails_closed(tmp_path, damage):
    memory = Memory(tmp_path / "memory")
    origin = champions.load(memory, BASE)
    champions.commit(memory, BASE, origin, _row(memory, origin, "passed"))
    state_file = champions._location(memory, BASE)
    if damage == "tag":
        state_file.write_text('{"state":{},"tag":"' + "0" * 64 + '"}')
    elif damage == "symlink":
        real_path = state_file.with_suffix(".elsewhere")
        state_file.rename(real_path)
        os.symlink(real_path, state_file)
    else:
        from ironmule._experience_store import KEY
        (memory.root / KEY).unlink()
    with pytest.raises((OSError, ValueError)):
        champions.load(memory, BASE)


def test_withdrawal_seal_invalidates_older_active_and_still_allows_rollback(tmp_path):
    memory = Memory(tmp_path / "memory")
    origin = champions.load(memory, BASE)
    promoted = champions.commit(memory, BASE, origin, _row(memory, origin, "passed"))
    reduction_session._seal(memory, BASE, None, write=True, revoke=promoted.active)
    with pytest.raises(ValueError, match="withdrawn"):
        champions.load(memory, BASE)
    with pytest.raises(ValueError, match="withdrawn"):
        champions.commit(memory, BASE, promoted, _row(memory, promoted, "veto"))
    rollback = _row(memory, promoted, "withdrawn", generation=0, active=None)
    state = champions.commit(memory, BASE, promoted, rollback)
    assert champions.load(memory, BASE) == state


def test_rejected_transition_leaves_pointer_intact(tmp_path):
    memory = Memory(tmp_path / "memory")
    origin = champions.load(memory, BASE)
    promoted = champions.commit(memory, BASE, origin, _row(memory, origin, "passed"))
    bad = _row(memory, promoted, "error", generation=2)
    with pytest.raises(ValueError, match="changes the champion"):
        champions.commit(memory, BASE, promoted, bad)
    assert champions.load(memory, BASE) == promoted


def test_an_event_with_a_withdrawal_seal_cannot_be_promoted(tmp_path):
    memory = Memory(tmp_path / "memory")
    origin = champions.load(memory, BASE)
    event = _row(memory, origin, "passed")
    reduction_session._seal(memory, BASE, None, write=True, revoke=event)
    with pytest.raises(ValueError, match="withdrawn champion promotion"):
        champions.commit(memory, BASE, origin, event)
    assert champions.load(memory, BASE) == origin
