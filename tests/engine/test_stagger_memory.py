"""Synthetic queue traces exercise transfer checks. They do not measure performance."""
import stat
from copy import deepcopy
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pytest
from test_load_memory import _rebind, adaptive, extract, study  # noqa: F401

from ironmule import experience, load_memory
from ironmule._experience_store import encode, sha
from lab.portable_gpu import load_advice, paired_35b, paired_watch


def _pairs(*rows):
    return [[[[n, 16 - n]] for n in pair] for pair in rows]


def test_stagger_requires_both_orders_and_prefers_the_weaker_support():
    fit = load_memory.fit_stagger
    assert fit(_pairs((2, 2), (10, 10), (4, 4), (9, 9), (11, 11), (7, 5))) is None
    assert fit([[[[7, 9]], [[7, 1], [1, 7]]]]) is None
    assert fit(_pairs((5, 5), (8, 8))) == 5
    assert fit(_pairs((5, 5), (8, 8), (2, 8))) == 8
    assert fit(_pairs((5, 5), (5, 8), (5, 8), (5, 2), (8, 10), (8, 10))) == 8


@pytest.mark.parametrize("bad", [[], [[]], [[True, 15]], [[7, 8]], [[16, -1], [1, 0]], [[7.0, 9]]])
def test_malformed_group_is_never_an_abstention(bad):
    with pytest.raises(ValueError):
        load_memory.fit_stagger([*_pairs((7, 7)), [[[7, 9]], bad]])


def _period(scope, index, prefix):
    seed = paired_35b.SEEDS[index]
    dispatch = {"batch_us": 0, "sent_us": 3, "ready_us": 4, "frame_us": 5, "second_us": 6, "consumers": prefix}
    event = {"capacity": 16, "depth": prefix, "joined": 0, "drained": 0, "streamed": 16-prefix,
             "waited_us": 0, "first_us": 4, "limit_ms": 0, "scan_us": 1, "drain_us": 2,
             "drain_gaps_us": [], "dispatch": dispatch}

    def worker(count):
        trace = {"groups": int(bool(count)), "covered": count, "drained": 0, "drain_checks": int(bool(count)),
                 "events": [event] if count else [], "version": scope["runtime"]["arrival_policy"]}
        return {"requests": {"completed": count}, "arrivals": trace, "prefill": {"prompts": 0}}

    waves = [{"width": 16, "requests": [{}]*16, "worker": worker(16), "elapsed_s": 1}, {"width": 2, "requests": [{}, {}]}]
    result = {"seed": seed, "workload_sha256": scope["workloads"][index], "passed": True, "quality_waves": waves,
              "copy_waves": [{"worker": worker(0)}]}
    return {"seed": seed, "arms": [{"name": arm, "result": result if arm == "B" else {}}
                                   for arm in paired_watch.ORDERS[index]]}


def _fixture(root, data, fault=None):
    """Create tiny cumulative evidence bundles with pinned per-trial observations."""
    scope = data["scope"]
    scope["workloads"] = [paired_35b.workload_digest(seed) for seed in paired_35b.SEEDS]
    _rebind(data)
    data.update(attempts=[], transfers={"audit.json": sha(b"{}")})
    (root / "audit.json").write_bytes(b"{}")
    entries, waves = {}, []
    for i, (trial, bundle) in enumerate(zip(data["trials"], load_advice._BUNDLES, strict=True)):
        archive = {"scope": scope}
        if i:
            data["attempts"].append({"strategy": trial["strategy"]})
            periods = []
            for index, n in enumerate(((9, 4), (7, 7), (6, 7))[i-1]):
                periods.append(_period(scope, index, n))
                waves.append({"attempt": i, "order": index+1, "width": 16,
                              "groups": [{"initial_sent": n, "streamed": 16-n, "consumers": n}]})
            archive = {"champion": scope, "scope": dict(scope, strategy=trial["strategy"]), "rounds": periods}
        if i == 2:
            result = periods[1]["arms"][0]["result"]
            if fault == "order":
                periods[1]["arms"].reverse()
            if fault == "consumers":
                result["quality_waves"][0]["worker"]["arrivals"]["events"][0]["dispatch"]["consumers"] += 1
            if fault == "width":
                result["quality_waves"][0]["requests"].pop()
            if fault == "workload":
                result["workload_sha256"] = "0"*64
            if fault == "parent":
                archive["champion"] = dict(scope, binary={})
            if fault == "prior":
                entries["2/archive.json"] = {}
            if fault == "path":
                entries["../unsafe.json"] = {}
            if fault == "summary":
                waves[-1]["groups"][0].update(initial_sent=6, consumers=6, streamed=10)
        entries[f"{i+1}/archive.json"] = archive
        entries[f"{i+1}/after.json"] = {"event": trial["event"], "active": trial["active"]}
        with ZipFile(root / bundle, "x") as z:
            for name, value in entries.items():
                info = ZipInfo(name)
                info.external_attr = (stat.S_IFREG | 0o600) << 16
                z.writestr(info, encode(value), compress_type=ZIP_DEFLATED)
        data["transfers"][bundle] = sha((root / bundle).read_bytes())
    if fault == "tamper":
        (root / "g2.zip").write_bytes((root / "g2.zip").read_bytes() + b"x")
    if fault != "missing":
        (root / "timelines.json").write_bytes(encode({"observed_only": True, "serving_authorized": False, "waves": waves}))
    if fault == "mixed":
        (root / "mixed.json").write_bytes(encode({"diagnostic_only": True, "serving_authorized": True, "trials": []}))
    raw = encode(data)
    path = root / "measurement.json"
    path.write_bytes(raw)
    return path, sha(raw)


def test_private_replay_restarts_without_exporting_group_data(tmp_path, adaptive):  # noqa: F811
    path, pin = _fixture(tmp_path, adaptive)
    (tmp_path / "timelines.py").write_text("raise RuntimeError('untrusted source')")
    store = tmp_path / "state"
    ordinary = load_advice.derive(path, pin, store)
    for _ in range(2):
        assert load_advice.derive(path, pin, store, stagger=True) == 7
    legacy, fresh = experience.Memory(store / "load-advice").entries()
    assert "stagger" not in legacy["payload"]
    restored = load_memory.restore(store, fresh["id"])
    assert restored["stagger"] == _pairs((9, 4), (7, 7), (6, 7))
    assert restored["serving_authorized"] is False
    assert load_memory.compact(restored) == ordinary
    assert set(ordinary) == {"source", "loads"} and ordinary["source"] == pin


@pytest.mark.parametrize("fault", ["order", "consumers", "width", "workload", "parent", "prior",
                                   "path", "summary", "tamper", "missing", "mixed"])
def test_unbound_split_cannot_write_memory(tmp_path, adaptive, fault):  # noqa: F811
    path, pin = _fixture(tmp_path, adaptive, fault)
    with pytest.raises(ValueError):
        load_advice.derive(path, pin, tmp_path / "state", stagger=True)
    assert not (tmp_path / "state").exists()
    assert not (tmp_path.parent / "unsafe.json").exists()


def test_future_transfer_requires_the_bound_cohort_and_capacity(adaptive):  # noqa: F811
    adaptive["scope"]["runtime"].update(stagger_dispatch="observed-split-v1", stagger_prefix=7)
    _rebind(adaptive)
    for trial, receipt in zip(adaptive["trials"][1:], adaptive["raw_recalculation"][1:], strict=True):
        trial["strategy"].pop("bins")
        trial["strategy"]["cohort"] = 7
        for timing in receipt["orders"]:
            for load in ("2", "4", "8", "16", "aggregate"):
                timing["arrivals"]["B"][load].update(cohort_deferrals=0, cohort_capacity_bound=0)
            panel = timing["arrivals"]["B"]["quality"]
            panel.update(bin_enabled=False, bin_moves_by_wave=[0, 0], bin_capacity_bound_by_wave=[0, 0],
                         bin_moves=0, bin_capacity_bound=0, cohort_enabled=True, cohort_deferrals=1,
                         cohort_deferrals_by_wave=[1, 0], cohort_capacity_bound=1, cohort_capacity_bound_by_wave=[1, 0])
    assert load_memory.compact(extract(adaptive))["source"] == sha(encode(adaptive))
    for change in ({"cohort_enabled": False}, {"cohort_deferrals": 0}, {"cohort_deferrals_by_wave": [0, 1]},
                   {"cohort_deferrals_by_wave": [0, 1], "cohort_capacity_bound_by_wave": [0, 1]}):
        invalid = deepcopy(adaptive)
        invalid["raw_recalculation"][-1]["orders"][1]["arrivals"]["B"]["quality"].update(change)
        with pytest.raises(ValueError):
            extract(invalid)
    invalid = deepcopy(adaptive)
    invalid["raw_recalculation"][-1]["orders"][1]["arrivals"]["B"]["8"]["cohort_deferrals"] = 1
    with pytest.raises(ValueError):
        extract(invalid)
    adaptive["trials"][-1]["strategy"]["cohort"] = 6
    with pytest.raises(ValueError):
        extract(adaptive)
