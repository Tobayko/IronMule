"""Synthetic receipt pairs exercise advisory retention without serving or timing claims."""
import json
import sqlite3
import sys
from contextlib import closing
from copy import deepcopy

import pytest
import test_stagger_memory as fixtures
from test_load_memory import adaptive, extract, study  # noqa: F401

from ironmule import experience, load_memory
from ironmule._experience_store import DB, encode
from lab.portable_gpu import stagger_history


def _studies(root, profile, monkeypatch, *, fault=None, prefixes=(4, 3, 7, 5, 3, 14)):
    (root / "prior").mkdir()
    (root / "latest").mkdir()
    new = deepcopy(profile)
    prior, prior_sha = fixtures._fixture(root / "prior", profile)
    new["scope"]["runtime"]["load_advice"] = load_memory.compact(extract(profile))
    new["scope"]["hardware"]["device_sha256"] = "a"*64
    if fault == "model":
        new["scope"]["gguf_sha256"] = "f"*64
    parent = "5"*64
    new["records"][1]["parent"] = new["reported_winner"] = parent
    for i, (trial, result) in enumerate(zip(new["trials"], new["raw_recalculation"], strict=True)):
        event = str(5+i)*64
        if fault == "shared_event" and i == 2:
            event = profile["trials"][1]["event"]
        trial.update(event=event, active=parent, parent=parent if i else None)
        result.update(decision=event, retained=parent)
        if i:
            trial["strategy"]["layout"]["parent"] = parent
    # Vary only the fixture generator. The actual readers and journal run unchanged.
    calls = iter(prefixes)
    original = fixtures._period
    with monkeypatch.context() as patch:
        patch.setattr(fixtures, "_period", lambda scope, i, _: original(scope, i, next(calls)))
        latest, latest_sha = fixtures._fixture(root / "latest", new)
    summary = latest.with_name("timelines.json")
    data = json.loads(summary.read_bytes())
    for n, wave in zip(prefixes, data["waves"], strict=True):
        wave["groups"][0].update(initial_sent=n, streamed=16-n, consumers=n)
    summary.write_bytes(encode(data))
    return latest, latest_sha, prior, prior_sha, root / "state"


def test_current_order_support_has_priority_and_partial_groups_cannot_revive_history():
    pairs = fixtures._pairs
    older = pairs((9, 4), (7, 7), (6, 7))
    assert stagger_history._select(pairs((7, 6), (6, 8)), older) == 6
    assert stagger_history._select(pairs((5, 8), (2, 10)), older) is None
    assert stagger_history._select([[[[7, 2], [6, 1]], [[3, 13]]]], older) is None
    assert stagger_history._select(pairs((7, 4)), pairs((6, 7))) is None
    assert stagger_history._select(pairs((2, 7)), older) == 7


def test_history_replays_distinct_receipts_across_device_and_restart(tmp_path, adaptive, monkeypatch):  # noqa: F811
    args = _studies(tmp_path, adaptive, monkeypatch)
    for _ in range(2):
        assert stagger_history.derive(*args) == 7
    memory = experience.Memory(args[-1] / "load-advice")
    old, new = memory.entries(kind=load_memory.KIND)
    assert all(not row["imported"] and not row["payload"]["serving_authorized"] for row in (old, new))
    assert old["scope"]["task"] == new["scope"]["task"]
    assert old["scope"]["device"] != new["scope"]["device"]
    assert old["scope"]["source"] == args[3] and new["scope"]["source"] == args[1]
    assert load_memory.fit_stagger(old["payload"]["stagger"]) == 7
    assert load_memory.fit_stagger(new["payload"]["stagger"]) is None
    other = tmp_path / "imported"
    experience.Memory(other / "load-advice").import_file(memory.export(tmp_path / "export.zip"))
    with pytest.raises(ValueError, match="imported"):
        stagger_history.derive(*args[:-1], other)
    assert all(r["imported"] for r in experience.Memory(other / "load-advice").entries())
    with closing(sqlite3.connect(memory.root / DB)) as db:
        db.execute("UPDATE records SET body = ? WHERE seq = 1", (b"{}",))
        db.commit()
    with pytest.raises(ValueError):
        stagger_history.derive(*args)


@pytest.mark.parametrize("fault", ["identical", "first_pin", "prior_pin", "shared_event", "model", "reverse", "receipt"])
def test_invalid_history_never_writes_a_proposal(tmp_path, adaptive, monkeypatch, fault):  # noqa: F811
    current, pin, prior, old_pin, store = _studies(tmp_path, adaptive, monkeypatch, fault=fault)
    if fault == "identical":
        current, pin = prior, old_pin
    elif fault == "first_pin":
        pin = "f"*64
    elif fault == "prior_pin":
        old_pin = "a"*64
    elif fault == "reverse":
        current, pin, prior, old_pin = prior, old_pin, current, pin
    elif fault == "receipt":
        prior.with_name("last.zip").write_bytes(b"damaged")
    with pytest.raises(ValueError):
        stagger_history.derive(current, pin, prior, old_pin, store)
    assert not store.exists()


@pytest.mark.parametrize(("prefixes", "expected"), [((6, 4, 7, 5, 3, 6), "6\n"), ((4, 3, 8, 5, 3, 14), "null\n")])
def test_explicit_pair_cli_outputs_only_a_probe_or_null(
        tmp_path, adaptive, monkeypatch, capsys, prefixes, expected):  # noqa: F811
    current, pin, prior, old_pin, store = _studies(tmp_path, adaptive, monkeypatch, prefixes=prefixes)
    monkeypatch.setattr(sys, "argv", ["stagger_history", str(current), "--sha256", pin, "--prior", str(prior),
                                    "--prior-sha256", old_pin, "--store", str(store)])
    stagger_history.main()
    assert capsys.readouterr().out == expected
