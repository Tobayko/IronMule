"""Audit the archived race independently of any GPU, private state or provisioning."""
from copy import deepcopy
import json

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_race_replay as replay


def test_separate_test_targets_and_detect_changed_archive_even_with_updated_outer_hash(monkeypatch):
    raw = replay.DATA.read_bytes()
    train, offers, grades = replay._split(raw)
    assert len({h["device"] for h in train}) == len(train) == 4
    assert tuple(offers) == tuple(grades) == replay.TEST
    assert all(len(offers[k]) == len(grades[k]) == 3 for k in replay.TEST)
    assert all(set(b) == {"forward", "cost"} for rows in offers.values() for b in rows)
    assert all(set(b) == {"reverse", "validation_ms"} for rows in grades.values() for b in rows)
    data = json.loads(raw)
    data["hosts"][4][2]["reverse"][0][0] += 0.125
    changed = json.dumps(data).encode()
    with pytest.raises(ValueError, match="changed timing archive"):
        replay._split(changed)
    # First seven hosts are also recorded by a separately pinned earlier study.
    monkeypatch.setattr(replay, "DIGEST", sha(changed))
    with pytest.raises(ValueError, match="inconsistent earlier controls"):
        replay._split(changed)


def test_late_validation_timings_cannot_change_training_or_offers(monkeypatch):
    raw = replay.DATA.read_bytes()
    train, offers, held = replay._split(raw)
    expected = deepcopy(held)
    data = json.loads(raw)
    expected["width"][1]["reverse"][0][0] *= 2
    data["hosts"][-1][1]["reverse"][0][0] *= 2
    modified = json.dumps(data).encode()
    monkeypatch.setattr(replay, "DIGEST", sha(modified))
    new_train, new_offers, new_held = replay._split(modified)
    assert train == new_train and offers == new_offers
    assert held != new_held == expected
