"""Check whether admissions and performance both support the pre-send hypothesis."""
import json
import math
from collections import Counter
from statistics import median

from test_short_wave_claims import (
    BASE,
    COPY_COUNTS,
    COPY_WIDTHS,
    ORDERS,
    SEEDS,
    _check_order,
    _check_times,
    _positive,
)
from test_wake_claims import SOURCE as PREVIOUS
from test_wake_claims import _check_arm, _read

from lab.portable_gpu import profile_trial, profile_watch

SOURCE = "4f5683045bb229bd47cffd9fbe6a7735ab251a76de0457a60696afa102b923d2"


def test_before_send_requires_prior_misses_and_new_measurements():
    service = _read("before-35b")
    assert service["previous"] == PREVIOUS == _read("wake-35b")["artifact"]
    assert service["before_send"] == profile_watch.BEFORE == profile_trial.before_advice(
        profile_trial.TIMING.read_bytes(), profile_trial.WAKE_RESULT.read_bytes(), profile_trial.WAKE_WAVES.read_bytes())
    short, panels = _read("wake"), _read("before")
    assert service["panel_receipts"] == [p["receipt"] for p in panels] == [
        "b2ff4dde4f4e10e53b56741174fa8cc48088c5debd481917141c4b6bd96f9c3b",
        "8cf6201d9445a08292502bd87fe5815171ec01cfbb7984d97dc8fd2ca004776a",
    ]
    closed = profile_watch.STALE + profile_watch.V25 + profile_watch.PREVIOUS_SHORT + profile_watch.PREVIOUS_WAKE
    assert len(set(closed).union(service["panel_receipts"])) == 14
    for panel, protocol in zip(panels, short[-2:], strict=True):
        fixed = {k: v for k, v in protocol.items() if k not in ("summary", "medians", "hardware", "receipt")}
        assert all(panel[k] == v for k, v in fixed.items())
        assert panel["hardware"] == service["hardware"]
        assert panel["serving_authorized"] is panel["http_comparison"] is False
        mode = panel["isolated_pick"]
        rows = panel["medians"][mode]
        assert len(rows) == 18 * len(panel["prompt_rows"])
        for row in rows:
            _positive(row, 3)
        gains = [1 - b / min(a, aa) for a, b, aa in rows]
        assert min(gains) > 0
        assert panel["summary"] == {mode: {"wins": len(rows), "losses": 0, "ties": 0,
                                          "best": max(gains), "worst": min(gains), "median": median(gains)}}

def _check_probes(trial):
    probes, strategy = trial["short_probes"], trial["strategy"]
    plans = [p["plan"] for p in probes]
    anchor = dict(BASE, stripe=8, burst=1)
    assert plans[:4] == [BASE, anchor, dict(anchor, stripe=32), dict(anchor, packed=1)]
    # Discovery is bracketed by the parent. Finalists must have been observed
    # before the second parent control and repeated after it.
    boundary = plans.index(BASE, 1)
    assert 4 <= boundary <= 5
    assert len({tuple(sorted(p.items())) for p in plans[:boundary]}) == boundary
    finalists = plans[boundary + 1:]
    assert strategy in finalists and 1 <= len(finalists) <= 2
    assert all(p in plans[1:boundary] for p in finalists)
    assert len(finalists) == 1 or finalists[0] != finalists[1]
    for plan in (BASE, strategy):
        assert sum(p["plan"] == plan and "timings" in p for p in probes) == 2
    for probe in probes:
        plan = probe["plan"]
        assert all(type(v) is int for v in plan.values())
        assert plan == dict(BASE, stripe=plan["stripe"], burst=plan["burst"], packed=plan["packed"])
        assert plan == BASE or plan["stripe"] in (8, 32) and plan["burst"] == 1 and plan["packed"] in (0, 1)
        if "error" in probe:
            assert probe == {"plan": plan, "error": True} and plan not in (BASE, strategy)
            continue
        _check_times(probe["timings"], plan != BASE)
        assert len(probe["staggered_ns"]) == 4
        for first, last, done, end, wall in probe["staggered_ns"]:
            assert 0 < first <= last <= end <= wall < 120_000_000_000 and first <= done <= end
        for i in (0, 2):
            lead, joined = probe["staggered_ns"][i:i + 2]
            assert lead[-1] == joined[-1] > joined[-2]
    _check_times(trial["confirm_short_ns"], True)


def _check_drains(trial, order, rows, observed):
    joins, capacity = [], []
    for n, r in enumerate(rows):
        width, first_group, drained, possible = r[0], r[4], r[10], r[11]
        assert type(drained) is int and 0 <= drained < first_group <= width
        joins.append(drained)
        observed["waves"] += 1
        observed["active"] += bool(drained)
        observed["admissions"] += drained
        if n < len(COPY_WIDTHS):
            assert type(possible) is int and possible == first_group // 2 - (first_group - drained) // 2
            capacity.append(possible)
            if width in (4, 8):
                observed["extra"] += possible
                observed["missed"] += r[2] < r[1]
        else:
            assert possible is None
    assert trial["before_joins"][order] == joins
    assert trial["extra_pair_capacity"][order] == capacity
    prefix = ",".join(ORDERS[order]) + ": "
    narrow = any(c and width in (4, 8) for c, width in zip(capacity, COPY_WIDTHS, strict=True))
    for label, active in (("no additional pre-send pair capacity at four or eight clients", narrow),
                          ("no pre-send admission in the mixed group of sixteen", joins[-2])):
        assert (prefix + label in trial["reasons"]) == (not active)
    observed["narrow"] += narrow
    observed["mixed16"] += bool(joins[-2])


def test_http_service_replays_both_orders_against_local_controls():
    service, waves = _read("before-35b"), _read("before-waves")
    assert service["artifact"] == waves["source"] == SOURCE and service["before_send"] == "fifo-before-v1"
    assert service["hardware"]["gpu"] == "NVIDIA RTX A6000" and service["hardware"]["cc"] == "8.6"
    assert service["model"] == "Qwen3.5-35B-A3B Q4_K_M"
    assert service["sha256"] == "3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375"
    assert service["release_authorized"] is service["matched_vllm"] is False
    assert service["seeds"] == SEEDS and service["orders"] == [",".join(row) for row in ORDERS]
    assert service["columns"] == waves["arms"] == ORDERS[0]
    assert service["copy_schedule"] == COPY_WIDTHS[::2] and service["repetitions_per_step"] == 2
    assert service["probe_columns"] == ["prompt_tokens", "first_ns", "end_ns"]
    assert waves["columns"] == ["width", "max_pairs", "observed_pairs", "paired_rows", "initial_group",
                                "first_stream_us", "median_ms", "last_ms", "elapsed_ms", "streamed", "drained",
                                "additional_copy_pairs"]
    trials = service["trials"]
    assert [t["status"] for t in trials] == ["passed", "veto", "veto", "veto"]
    assert service["qualified_generations"] == 1
    assert service["http_answers"] == 2544 == sum(t["correct"] for t in trials)
    spreads, losses, observed = [], Counter(), Counter()
    for i, (trial, periods) in enumerate(zip(trials, waves["trials"], strict=True)):
        assert trial["correct"] == 636 and trial["parent"] == ("G1" if i else "original")
        assert bool(trial["reasons"]) == (trial["status"] == "veto") and len(set(trial["reasons"])) == len(trial["reasons"])
        dispersion = sorted(spreads)[math.ceil(.75 * i) - 1] if i else 0
        assert trial["minimum_gain"] == max(.01, dispersion) + .02 * (max(0, i - 1) / (i + 4))
        if i:
            _check_probes(trial)
            assert trial["strategy"] not in [t["strategy"] for t in trials[:i]]
            assert trial["strategy"]["burst"] == 1
            assert all(len(trial[k]) == 2 for k in ("before_joins", "extra_pair_capacity", "mixed_calls", "copy_calls"))
        else:
            assert trial["strategy"] is None and "before_joins" not in trial
        assert len(periods) == 2
        for j, (arms, metrics) in enumerate(zip(periods, trial["measurements"], strict=True)):
            assert list(arms) == ORDERS[j]
            _check_order(trial, j, metrics)
            for col, arm in enumerate(waves["arms"]):
                _check_arm([r[:11] for r in arms[arm]], metrics, col,
                           original=not i and arm != "B", before_send=True)
                if not i or arm != "B":
                    assert not any(row[10] or row[11] for row in arms[arm])
            if not i:
                continue
            candidate = arms["B"]
            assert trial["copy_calls"][j] == [39 * r[2] for r in candidate[:-2]]
            assert trial["mixed_calls"][j] == [39 * (r[0] - r[2]) for r in candidate[-2:]]
            _check_drains(trial, j, candidate, observed)
            for load in (*COPY_COUNTS, "aggregate", "mixed", "last2"):
                for metric in ("ttft_p50_ms", "ttft_p95_ms", "output_tps"):
                    a, b, aa = metrics[load][metric]
                    losses[load, metric] += b < max(a, aa) if metric == "output_tps" else b > min(a, aa)
        controls = [p["aggregate"]["output_tps"][::2] for p in trial["measurements"]]
        spreads.append(max(abs(a - aa) / max(a, aa) for a, aa in controls))
    assert observed == {"waves": 96, "active": 85, "admissions": 356, "extra": 104, "missed": 6,
                        "narrow": 6, "mixed16": 6}
    assert losses["last2", "ttft_p50_ms"] == losses["aggregate", "output_tps"] == 0
    assert losses["last2", "ttft_p95_ms"] == 5
    assert losses["mixed", "output_tps"] == 2 and losses["mixed", "ttft_p50_ms"] == 3
    assert losses["2", "output_tps"] == 4
    assert all(losses[load, "output_tps"] == 0 for load in ("4", "8", "16"))
    assert all(any("learned gain guard" in r for r in t["reasons"]) for t in trials[1:])


def test_possible_pairs_are_separate_from_observed_calls():
    waves = _read("before-waves")["trials"][1:]
    orders = [order for trial in waves for order in trial]
    measured = {arm: [sum(r[2] for r in order[arm] if r[0] in (4, 8)) for order in orders]
                for arm in ORDERS[0]}
    assert measured["B"] == [24, 23, 22, 24, 23, 22]
    assert sum(measured["B"]) == 138
    assert sum(max(a, aa) for a, aa in zip(measured["A"], measured["AA"], strict=True)) == 122
    assert all(b > max(a, aa) for a, b, aa in zip(*(measured[k] for k in ORDERS[0]), strict=True))
    assert all(order["B"][-2][2] == 6 for order in orders)


def test_prefix_probe_remains_cpu_only_with_a_new_grid():
    from lab.portable_gpu import profile_overlap as prefix
    from lab.portable_gpu import profile_panel

    path = prefix.RESULTS / "overlap-cpu-20261222.json"
    data = json.loads(path.read_bytes())
    assert data["cpu_model_sha256"] == prefix.CPU_REFERENCE and data["gpu_layers"] == 0
    assert data["model"] == "Qwen3.5-0.8B" and data["advice"] == prefix.advise()
    assert data["rows"] == [52, 29] and data["outside_isolated_panel"] == [29]
    assert data["compile_only"] is True and data["device_measurements"] == 0
    assert data["isolated_sources"] == {k: prefix.sha(v) for k, v in prefix.panel_sources().items()}
    assert data["build"] == prefix.sha(prefix.encode(data["panel"]))
    assert data["build"] == "1277a374304c1e34d148e10a1a3bb8ed3dc3110ac24118cb1355949fc030cdda"
    assert data["panel"]["lengths"] == [*profile_panel.LENGTHS, 29]
    assert data["host_values_per_arm"] == sum(data["panel"]["lengths"]) * 3 * 512 * 8 == 6_352_896
    records = data["records"]
    assert [r["seed"] for r in records] == [s for s in SEEDS for _ in range(2)]
    assert len({r["prompts_sha256"] for r in records}) == 2
    for a, b in zip(records[::2], records[1::2], strict=True):
        assert a["order"] == ["long-first", "paired-prefix", "short-first"]
        assert b["order"] == ["paired-prefix", "long-first", "short-first"]
        assert a["prompts_sha256"] == b["prompts_sha256"]
        assert a["output_sha256"] == b["output_sha256"]
        assert a["tokens"] == b["tokens"] == [3, 6]
