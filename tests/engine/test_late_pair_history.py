"""Reconstruct missed pairs on synthetic copy waves. No fixture grants serving rights."""
import sys
from copy import deepcopy

import pytest
from test_load_memory import extract, study  # noqa: F401
from test_odd_policy import _profile
from test_paired_watch import archive  # noqa: F401
from test_tail_history import _record

from ironmule import experience, load_memory
from ironmule._experience_store import encode, sha
from lab.portable_gpu import late_pair_history as history
from lab.portable_gpu import odd_feedback, paired_35b


def _event(candidate, failed):
    row = {"capacity": 16, "depth": 4, "joined": 0, "drained": 0, "drain_gaps_us": [],
           "first_us": None, "scan_us": None, "drain_us": None, "limit_ms": 0, "waited_us": 0, "streamed": 0}
    if candidate:
        row.update(early=None, partial=None, scan_us=10, drain_us=15,
                   dispatch={"batch_us": 5, "sent_us": 20, "ready_us": 25, "frame_us": 35,
                             "second_us": 40, "consumers": 3 if failed else 4})
        if failed:
            row.update(depth=1, drained=2, first_us=2, drain_gaps_us=[2, 4], streamed=1)
    return row


def _arm(arm, miss):
    result = arm["result"]
    candidate = arm["name"] == "B"
    initial = {"prefill": {"calls": 0, "prompts": 0, "rows": 0},
               "arrivals": {"groups": 0, "events": []}}
    if candidate:
        initial["prefill"].update(odd_checks=0, odd_caught=0, odd_waits=0)
    previous = arm["before"] = initial
    for wave in result["copy_waves"]:
        state = wave["worker"] = deepcopy(previous)
        previous = state
        if wave["width"] != 4:
            continue
        position = state["arrivals"]["groups"]
        failed = miss and position == 2
        state["arrivals"]["groups"] += 1
        state["arrivals"]["events"].append(_event(candidate, failed))
        pairs = 1 if failed else 2
        prefill = state["prefill"]
        prefill["calls"] += pairs
        prefill["prompts"] += 2*pairs
        prefill["rows"] += 298*pairs
        for request in wave["requests"]:
            request.update(prompt_tokens=149, total_tokens=149 + request["completion_tokens"])
            request["ttft_ms"] += position / 100 + int(result["seed"] == paired_35b.SEEDS[1]) / 10
        if failed:
            prefill.update(odd_checks=1, odd_waits=1)
            # B beats A but trails AA. Comparing to the weaker control would miss this case.
            wave["requests"][2]["ttft_ms"] = 49.
    result["metrics"] = paired_35b._summarize(result["copy_waves"])
    n = int(miss)
    return {"4": {"waves": 4, "requests": 16, "groups": 4, "prefill_pairs": 8 - n, "grouped": 16 - 2*n,
                  "ungrouped": 2*n, "incompletely_grouped_waves": n, "early_events_by_wave": [[], [], [], []],
                  "early_enabled": candidate, "early_count": 0, "odd_checks": n, "odd_waits": n, "odd_caught": 0}}


@pytest.fixture
def signals(archive):  # noqa: F811
    scope, _ = _profile()
    scope["strategy"] = {"layout": {"dual": True, "short_bits": [0, 1, 3]}, "burst": 1, "stripe": 0,
                         "stripe_map": [8, 16, 32], "gather": 0, "gather_map": [0]*8, "triple": 0}
    archive["scope"] = scope
    records = []
    for index, period in enumerate(archive["rounds"]):
        arrivals = {arm["name"]: _arm(arm, arm["name"] == "B" and index == 0) for arm in period["arms"]}
        records.append(dict(_record(period), arrivals=arrivals))
    return archive, {"orders": records, "reasons": ["A,B,AA: 4 ttft_p95_ms regressed"]}


def test_uses_the_stronger_control_and_rejects_replayed_request_timings(signals):
    seen = set()
    assert history._orders(*signals, seen) == [True, False]
    assert len(seen) == 24
    with pytest.raises(ValueError):
        history._orders(*signals, seen)


@pytest.mark.parametrize("fault", ["drain", "order", "missing", "rows", "timing", "control", "counter",
                                   "count", "gain", "label", "request", "extra", "summary"])
def test_held_out_copy_evidence_must_match_each_raw_wave(signals, fault):
    evidence, raw = signals
    period = evidence["rounds"][0]
    candidate = period["arms"][1]
    result = candidate["result"]
    tail = [w for w in result["copy_waves"] if w["width"] == 4][2]
    worker = tail["worker"]
    event = worker["arrivals"]["events"][-1]
    summary = raw["orders"][0]
    if fault == "drain":
        event["drain_gaps_us"] = [2, 11]
    if fault == "order":
        period["arms"].reverse()
    if fault == "missing":
        raw["orders"].pop()
    if fault == "rows":
        worker["prefill"]["rows"] += 2
    if fault == "timing":
        tail["requests"][2]["ttft_ms"] -= .01
    if fault == "control":
        summary["per_load"]["A"]["4"]["ttft_p95_ms"] += 1
    if fault == "counter":
        worker["prefill"]["odd_caught"] = False
    if fault == "count":
        event["dispatch"]["consumers"] = 4
    if fault == "gain":
        summary["relative_gains"]["4"]["output_tps"] *= -1
    if fault == "label":
        raw["reasons"].clear()
    if fault == "request":
        tail["requests"][0]["hardware_probe"] = True
    if fault == "extra":
        event["other"] = 1
    if fault == "summary":
        summary["arrivals"]["B"]["4"]["early_count"] = False
    with pytest.raises(ValueError):
        history._orders(evidence, raw, set())


@pytest.mark.parametrize("fault", ["caught", "early", "depth", "no wait"])
def test_only_the_missed_three_plus_one_rendezvous_is_evidence(signals, fault):
    evidence, _ = signals
    result = evidence["rounds"][0]["arms"][1]["result"]
    waves = result["copy_waves"]
    i = [i for i, wave in enumerate(waves) if wave["width"] == 4][2]
    before, wave, plan = waves[i-1]["worker"], waves[i], evidence["scope"]["strategy"]
    worker = wave["worker"]
    event = worker["arrivals"]["events"][-1]
    assert history._wave(before, wave, plan, 6)[-1]
    if fault == "caught":
        worker["prefill"]["odd_caught"] = 1
    if fault == "no wait":
        worker["prefill"]["odd_waits"] = 0
    if fault == "depth":
        event.update(depth=2, drained=1, drain_gaps_us=[2])
    if fault == "early":
        event["early"] = {"at_us": 24, "sent": 1, "matched": 1, "gaps_us": [22], "max_tokens": 128}
    assert not history._wave(before, wave, plan, 6)[-1]


def test_single_isolated_miss_requires_full_controls_and_no_other_request_over_the_floor():
    arms = {"A": (8, [39., 41.], []), "AA": (8, [40., 42.], []), "B": (7, [40., 43.], [43.])}
    gains = dict.fromkeys((*paired_35b.HIGHER, "ttft_p50_ms"), .01)
    gains["ttft_p95_ms"] = -.01
    assert history._isolate(arms, gains) is True
    for key in (*paired_35b.HIGHER, "ttft_p50_ms"):
        assert history._isolate(arms, dict(gains, **{key: 0.})) is None
    for broken in ({"A": (7, [39., 41.], [])}, {"AA": (7, [40., 42.], [])},
                   {"B": (7, [41., 43.], [43.])}, {"B": (7, [40., 43.], [40.])},
                   {"B": (8, [40., 43.], [])}, {"B": (6, [40., 43.], [40., 43.])}):
        assert history._isolate({**arms, **broken}, gains) is None


def test_both_studies_and_both_orders_required_including_every_negative_case():
    first = [[False, False], [True, False], [False, False]]
    second = [[False, False], [False, True], [False, False]]
    assert history._fit([first, second]) == {"studies": 2, "orders": 2}
    assert history._fit([first, first]) is None
    assert history._fit([[[False, False]] * 3, second]) is None
    second[-1][1] = None
    assert history._fit([first, second]) is None
    with pytest.raises(ValueError):
        history._fit([first, first[:2]])
    with pytest.raises(ValueError):
        history._fit([first, [first[0], [1, False], first[1]]])


def test_incomplete_or_reused_measurements_never_offer_a_poll(tmp_path, monkeypatch, capsys):
    paths = [tmp_path / name for name in ("early.json", "odd.json")]
    for i, path in enumerate(paths):
        path.write_bytes(encode({"scope": {"runtime": {"version": i}}, "trials": []}))
    old, new = [sha(path.read_bytes()) for path in paths]
    store = tmp_path / "memory"
    monkeypatch.setattr(sys, "argv", ["late_pair_history", *map(str, paths), "--previous-sha256", old,
                                      "--current-sha256", new, "--store", str(store)])
    history.main()
    assert capsys.readouterr().out == "null\n" and not store.exists()
    for a, b in ((old, old), ("f"*64, new), (old, "e"*64)):
        with pytest.raises(ValueError):
            history.derive(paths[0], a, paths[1], b, store)


def test_local_restart_keeps_both_sources_and_rejects_relabelled_feedback(tmp_path, study):  # noqa: F811
    current = extract(study)
    previous = extract(dict(study, fixture="earlier"))
    prior = {"source": current["binding"]["source"], "failed": 12, "attempts": 3, "split": 7}
    advice = {"source": previous["binding"]["source"], "current": prior["source"], "orders": 2, "studies": 2}
    odd_feedback._remember(tmp_path, current, prior)
    for _ in range(2):
        assert history._remember(tmp_path, previous, current, prior, advice) == advice
    memory = experience.Memory(tmp_path / "load-advice")
    memory.verify()
    entry, = memory.entries(kind=history.KIND, scope=current["binding"])
    parent, = memory.entries(kind=odd_feedback.KIND, scope=current["binding"])
    assert entry["payload"] == {"advice": advice, "serving_authorized": False}
    assert entry["dependencies"] == [load_memory.store(tmp_path, previous), parent["id"]]
    with pytest.raises(ValueError):
        history._remember(tmp_path, previous, current, dict(prior, failed=4), advice)
    with pytest.raises(ValueError):
        history._remember(tmp_path, current, previous, prior, advice)
    bundle = memory.export(tmp_path / "export.zip")
    foreign = tmp_path / "foreign"
    experience.Memory(foreign / "load-advice").import_file(bundle)
    with pytest.raises(ValueError):
        history._remember(foreign, previous, current, prior, advice)
