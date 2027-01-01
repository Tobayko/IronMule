"""The offline release check must reject bad evidence even when HTTP requests succeed."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

from tools import check_installed_chat as check


@pytest.mark.parametrize("damage", ["source", "library", "different-wheel", "external-cli", "missing-member"])
def test_installed_build_must_match_tested_archive_even_at_the_same_version(tmp_path, monkeypatch, damage):
    """The version alone cannot distinguish release candidates from the published wheel."""
    wheel = tmp_path / "ironmule-0.2.0-py3-none-any.whl"
    payload = {"ironmule_cli.py": b"cli", "ironmule_product/live_learning.py": b"learner",
               "ironmule_native/serving_learner/src/lib.rs": b"core",
               "ironmule-0.2.0.dist-info/RECORD": b"installer rewrites this"}
    for name, body in payload.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)

    def build(files):
        with zipfile.ZipFile(wheel, "w") as archive:
            for name in files:
                archive.writestr(name, payload[name])

    build(payload)
    spec = SimpleNamespace(origin=tmp_path / "ironmule_cli.py")
    package = SimpleNamespace(files=list(map(Path, payload)), version="0.2.0", locate_file=tmp_path.joinpath)
    monkeypatch.setattr(check.util, "find_spec", lambda _: spec)
    monkeypatch.setattr(check.metadata, "distribution", lambda _: package)
    (tmp_path / "ironmule-0.2.0.dist-info/RECORD").write_bytes(b"new local entries")
    assert check.installed_build(wheel) == ("0.2.0", sha256(wheel.read_bytes()).hexdigest())
    if damage == "source":
        (tmp_path / "ironmule_product/live_learning.py").write_bytes(b"changed")
    elif damage == "library":
        (tmp_path / "ironmule_native/serving_learner/src/lib.rs").write_bytes(b"changed")
    elif damage == "external-cli":
        spec.origin = tmp_path / "elsewhere.py"
        spec.origin.write_bytes(b"cli")
    elif damage == "missing-member":
        build([name for name in payload if not name.endswith(".rs")])
    else:
        payload["ironmule_cli.py"] = b"other"
        build(payload)
    with pytest.raises(check.CheckFailed) as err:
        check.installed_build(wheel)
    assert str(tmp_path) not in str(err.value)


def _status():
    return {"eligible": True, "mode": "active", "learning": {"real_updates": 4}, "model": {"observations": 5},
            "dreaming": {"synthetic_updates": 0},
            "persistence": {"restored": True, "save_error": None, "review_error": None, "journal_error": None,
                            "quarantined": None, "binding": {"runtime": {"ironmule": "fixture"}}, "binding_sha256": "a"}}


@pytest.mark.parametrize("section,key,bad", [
    ("learning", "real_updates", 3), ("learning", "real_updates", True), ("model", "observations", 0),
    ("dreaming", "synthetic_updates", -1), ("persistence", "restored", False), ("persistence", "save_error", "private"),
    ("persistence", "review_error", "private"), ("persistence", "binding_sha256", "b"),
])
def test_controlled_restart_must_actually_restore_this_learner(section, key, bad):
    state = _status()
    before = ("a", {"real_updates": 4, "observations": 5, "dream_steps": 0})
    # Nothing requires simulated updates when the predictive model is uncertain.
    assert check.check_start(state, "fixture", before) == before[1]
    state[section][key] = bad
    with pytest.raises(check.CheckFailed) as err:
        check.check_start(state, "fixture", before)
    assert "private" not in str(err.value)


def test_restart_sees_fresh_arithmetic_inputs_at_every_concurrency():
    def operands(later):
        batches = check.groups(later)
        assert {len(batch) for batch in batches} == {1, 2, 3}
        return [n for batch in batches for n in batch]

    training, after_restart = operands(False), operands(True)
    assert len(training) == 108 and len(after_restart) == 24
    assert set(training) == set(range(1, 8)) and set(after_restart) == set(range(8, 15))


def test_stopped_simulation_cannot_consume_attempts_in_an_unchanged_idle_window():
    state = {"rollouts": 24, "synthetic_updates": 0, "empty_slices": 3,
             "waiting_for_observation": True}
    before = check.dream_sample({"dreaming": state | {"private": "never include"}})
    assert before == state and check.check_idle(before, before)["at_seven_seconds"] == state
    with pytest.raises(check.CheckFailed, match="restarted"):
        check.check_idle(before, before | {"rollouts": 25})
    for bad in ({"empty_slices": 4}, {"rollouts": True}, {"waiting_for_observation": False}):
        with pytest.raises(check.CheckFailed):
            check.dream_sample({"dreaming": state | bad})
    active = state | {"empty_slices": 0, "waiting_for_observation": False}
    assert check.check_idle(active, state)["at_five_seconds"] == active
