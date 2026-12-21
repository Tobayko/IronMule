"""Offline reporting keeps independently replayed comparison bases distinct."""

import json

import pytest

from ironmule import reduce_codegen
from ironmule._experience_store import encode, sha
from ironmule.experience import Memory
from lab.portable_gpu import champion_store, generation_records


def decision(memory, base, shape, *, parent=None, generation=0, status="veto", values=(9, 8),
             previous=None, verdict_digest=None, origin=None, strategy=None, proposed_strategy=None):
    state = champion_store.load(memory, base)
    if previous is None:
        previous = state.event
    source = reduce_codegen.generate([shape], default=shape)
    scope = {**base, "shape": shape, "generated_sha256": sha(source), "binary": {"cuda": str(shape)}}
    if strategy is not None:
        scope["strategy"] = strategy
    passed = status == "passed"
    verdict = {"scope": scope, "champion": parent[1] if parent else None, "status": status, "passed": passed,
               "rounds": [{"seed": seed, "performance": {"aggregate": {"output_tps": {
                   "candidate": value, "relative_gain": value / 10 - 1, "stronger_control": 10}}}}
                   for seed, value in zip((23, 24), values, strict=True)]}
    if origin is not None:
        verdict["origin_binary"] = origin
    parent_id = parent[0] if parent else None
    data = {"parent": parent_id, "shape": shape, "status": status, "at_ns": 10, "generation": generation,
            "passed": passed, "oracle": {"matched": 40, "fallback_batches": 3},
            "verdict_sha256": verdict_digest or sha(encode(verdict)), "previous": previous}
    if not passed:
        data["active"] = parent_id
    if strategy is not None:
        data["strategy"] = strategy if proposed_strategy is None else proposed_strategy
    key = memory.append(generation_records.DECISION, base, data,
                        dependencies=list(dict.fromkeys(x for x in (parent_id, previous) if x)),
                        artifacts={"trial.json": encode({"test_replay": verdict}), "reduction.cu": source})
    champion_store.commit(memory, base, state, key)
    return key, scope


@pytest.fixture
def journal(tmp_path, monkeypatch):
    replays = []

    def judge(archive):
        replays.append(archive)
        return archive["test_replay"]

    monkeypatch.setattr(generation_records.paired_watch, "judge", judge)
    return Memory(tmp_path / "memory"), replays


def test_replays_local_records_per_comparator_seed_and_outcome(journal):
    memory, replays = journal
    base = {"hardware": "local"}
    first = decision(memory, base, [128, 4], generation=1, status="passed", values=(13, 14), origin={"cuda": "stock"})
    veto = decision(memory, base, [128, 8], parent=first, generation=1, values=(9, 11), previous=first[0])
    second = decision(memory, base, [128, 16], parent=first, generation=2, status="passed",
                      values=(15, 17), previous=veto[0])
    decision(memory, base, [128, 32], parent=second, generation=2, values=(18, 19), previous=second[0])
    result = generation_records.report(memory)
    assert len(replays) == 4
    assert [row["generation"] for row in result["chain"]] == [1, 1, 2, 2]
    assert [r["seed"] for r in result["chain"][1]["output_gain"]] == [23, 24]
    groups = {r["parent"]: r for r in result["records"]}
    assert groups[None]["origin_binary_sha256"] == sha(encode({"cuda": "stock"}))
    assert groups[first[0]]["records"]["23"]["aggregate"]["output_tps"]["veto"]["best_gain"]["id"] == veto[0]
    assert groups[first[0]]["records"]["24"]["aggregate"]["output_tps"]["passed"]["best_value"]["id"] == second[0]
    assert set(groups[second[0]]["records"]["23"]["aggregate"]["output_tps"]) == {"veto"}
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_withdrawal_blocks_qualification_records_for_winner_and_dependents(journal):
    memory, _ = journal
    base = {"hardware": "local"}
    first = decision(memory, base, [128, 4], generation=1, status="passed", values=(13, 14))
    veto = decision(memory, base, [128, 8], parent=first, generation=1, previous=first[0])
    state = champion_store.load(memory, base)
    key = memory.append(generation_records.DECISION, base, {"parent": first[0], "shape": [128, 4], "status": "withdrawn",
                                                      "active": None, "at_ns": 11, "generation": 0, "previous": veto[0]},
                  dependencies=[first[0], veto[0]])
    champion_store.commit(memory, base, state, key)
    result = generation_records.report(memory)
    assert result["records"] == []
    assert all(row["withdrawal_blocked"] for row in result["chain"][:2])


def test_imported_and_incomplete_rows_cannot_supply_peaks(journal, tmp_path):
    memory, replays = journal
    base = {"hardware": "local"}
    foreign = Memory(tmp_path / "other")
    decision(foreign, base, [128, 4], generation=1, status="passed")
    memory.import_file(foreign.export(tmp_path / "transfer.zip"))
    state = champion_store.load(memory, base)
    local = memory.append(generation_records.DECISION, base, {"parent": None, "shape": [128, 4], "status": "error", "previous": None,
                                                             "active": None, "at_ns": 10, "generation": 0})
    champion_store.commit(memory, base, state, local)
    result = generation_records.report(memory)
    assert [row["id"] for row in result["chain"]] == [local]
    assert result["records"] == replays == []


def test_report_rejects_mismatched_independent_verdict(journal):
    memory, _ = journal
    decision(memory, {"hardware": "local"}, [128, 4], verdict_digest="0" * 64)
    with pytest.raises(ValueError, match="unverified generation verdict"):
        generation_records.report(memory)


def test_local_withdrawal_seal_blocks_an_earlier_journal_snapshot(journal):
    memory, _ = journal
    base = {"hardware": "local"}
    first = decision(memory, base, [128, 4], generation=1, status="passed", values=(13, 14))
    backup = memory.backup(memory.root.parent / "backup.zip")
    generation_records.reduction_session._seal(memory, base, None, write=True, revoke=first[0])
    memory.restore(backup)
    result = generation_records.report(memory)
    assert result["records"] == []
    assert result["chain"][0]["withdrawal_blocked"] is True


def test_report_includes_strategy_and_rejects_mismatched_payload(journal):
    memory, _ = journal
    base, strategy = {"hardware": "local"}, {"schedule": "stable"}
    decision(memory, base, [128, 4], strategy=strategy)
    assert generation_records.report(memory)["chain"][0]["strategy"] == strategy
    decision(memory, base, [128, 8], strategy=strategy, proposed_strategy={"schedule": "wrong"})
    with pytest.raises(ValueError, match="generation trial scope mismatch"):
        generation_records.report(memory)


def test_only_a_committed_event_can_supply_records(journal, monkeypatch):
    memory, replays = journal
    base = {"hardware": "local"}
    first = decision(memory, base, [128, 4], generation=1, status="passed", values=(12, 14))
    with monkeypatch.context() as interrupted:
        interrupted.setattr(champion_store, "commit", lambda *args: None)
        abandoned = decision(memory, base, [128, 8], parent=first, generation=2, status="passed", values=(30, 32))
    veto = decision(memory, base, [128, 16], parent=first, generation=1, values=(11, 10))
    result = generation_records.report(memory)
    assert [r["id"] for r in result["chain"]] == [first[0], veto[0]]
    assert len(replays) == 2 and abandoned[0] not in json.dumps(result)
    assert len(list(memory.entries())) == 3
    champion_store._receipt(champion_store._location(memory, base)).unlink()
    with pytest.raises(ValueError, match="missing authenticated champion revision"):
        generation_records.report(memory)
