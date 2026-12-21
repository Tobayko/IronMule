"""Use pinned routing inputs only after an independently qualified, unchanged local G1."""
from argparse import Namespace
from copy import deepcopy

import pytest
from test_layout_generation import routes
from test_recovery_study import inputs  # noqa: F401

from ironmule import layout_policy
from ironmule._experience_store import encode, sha
from lab.portable_gpu import champion_store, generations, recovery_study


@pytest.fixture
def ready(inputs, monkeypatch):  # noqa: F811
    args, _, _ = inputs
    base = generations.binding(args)
    args.evolve = True
    state = champion_store.State(1, "b" * 64, "b" * 64, 1)
    h = Namespace(champion=base, state=state, trials=[{}], decisions={})
    monkeypatch.setattr(champion_store, "load", lambda *_: state)
    original = recovery_study._receipt
    observations = [routes() for _ in range(3)]

    def receipt(path, digest):
        study, retry = original(path, digest)
        study["trials"] = [{"status": "passed"}] + [
            {"status": "veto", "strategy": {"layout": {"routing": sha(encode(labels))}}}
            for labels in observations]
        return study, retry

    def archive(path, digest, previous, trial):
        source = receipt(args.prior_study, args.prior_sha256)[0]["scope"]
        i = recovery_study.load_advice._BUNDLES.index(path.name)
        if not i:
            return {"scope": source}
        return {"champion": source, "screen": {"routes": deepcopy(observations[i - 1])}}

    monkeypatch.setattr(recovery_study, "_receipt", receipt)
    monkeypatch.setattr(recovery_study.load_advice, "_receipt", archive)
    return args, h, base, observations


def test_fresh_layout_keeps_only_the_labels_and_binds_the_new_parent(ready):
    args, h, base, observations = ready
    labels = generations._routes(args, h, None, base)
    assert labels == routes() and set(labels) == {"train", "holdout"}
    assert layout_policy.select(labels, h.state.active)["parent"] == h.state.active
    observations[2]["holdout"].reverse()
    with pytest.raises(ValueError):
        generations._routes(args, h, None, base)


def test_lost_evidence_or_changed_runtime_invalidates_routing(ready):
    args, h, base, _ = ready
    changed = deepcopy(base)
    changed["runtime"]["packet_advice"]["pairs"] = 6
    with pytest.raises(ValueError):
        generations._routes(args, h, None, changed)
    args.prior_study.with_name("last.zip").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        generations._routes(args, h, None, base)


def test_no_fresh_route_reuse_for_a_missing_changed_or_advanced_champion(ready, monkeypatch):
    args, h, base, _ = ready
    assert generations._routes(args, Namespace(champion=None), None, base) is None
    h.trials.append({"strategy": {}})
    assert generations._routes(args, h, None, base) is None
    h.trials.pop()
    states = iter((h.state, champion_store.State()))
    monkeypatch.setattr(champion_store, "load", lambda *_: next(states))
    with pytest.raises(ValueError, match="parent changed"):
        generations._routes(args, h, None, base)
