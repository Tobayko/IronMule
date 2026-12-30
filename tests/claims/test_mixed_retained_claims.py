"""Recompute the staggered arrival study tables and qualification."""

import hashlib
import json
import math
import re
from itertools import takewhile
from pathlib import Path
from statistics import median

from measurement_archive import study_history

ROOT = Path(__file__).resolve().parents[2]
RESULTS = "lab/portable_gpu/results/rtx-a6000-mixed-retained-20261220.json"
RESULTS_SHA256 = "96f2d3d4c1ea9b925d2d795e0fc2b23c8bc137d6699d275a2409304a0291f627"
TITLE = "Retained arrival split on RTX A6000"
HEADER = "| Candidate | Regular tokens/s | Regular median TTFT | Mixed tokens/s | Mixed median TTFT |"
DIVIDER = "| --- | ---: | ---: | ---: | ---: |"
HIGHER = ("output_tps", "per_user_tps", "requests_per_s")
LOWER = ("ttft_p50_ms", "ttft_p95_ms", "latency_p50_ms", "latency_p95_ms")
LOADS = ("quality", "2", "4", "8", "16", "aggregate")
ORDERS = (["A", "B", "AA"], ["B", "A", "AA"])
BUNDLES = ("g1.zip", "g2.zip", "retry.zip", "last.zip")
ARMS = ("A", "AA", "B")
PAIR_COUNTS = ("pair_checks", "pair_waits", "pair_caught")
ODD_COUNTS = ("odd_checks", "odd_waits", "odd_caught")
ODD_COVERAGE = ("odd_eligible_groups", "odd_catchable_groups")


def _assert_table(document, rows, *, readme=False):
    headings = list(re.finditer(r"^(#{1,6}) (.+)$", document, re.MULTILINE))
    matches = []
    for i, heading in enumerate(headings):
        level, title = heading.groups()
        if readme and level != "###":
            continue
        if (title if readme else title.rsplit(" · ", 1)[-1]) == TITLE:
            matches.append((i, heading))
    assert len(matches) == 1
    i, heading = matches[0]
    end = next(
        (later.start() for later in headings[i + 1:] if len(later.group(1)) <= len(heading.group(1))),
        len(document),
    )
    lines = [line.rstrip() for line in document[heading.end():end].splitlines()]
    assert lines.count(HEADER) == 1
    table = list(takewhile(lambda line: line.startswith("|"), lines[lines.index(HEADER):]))
    assert table == [HEADER, DIVIDER, *rows]


def _gains(order):
    panels = order["per_load"]
    assert set(panels) == set(ARMS)
    assert set(order["relative_gains"]) == set(LOADS)
    assert all(set(panels[arm]) == set(LOADS) for arm in ARMS)
    assert order["aggregate"] == {arm: panels[arm]["aggregate"] for arm in ARMS}
    computed = {}
    for load in LOADS:
        recorded = order["relative_gains"][load]
        assert set(recorded) == set(HIGHER + LOWER)
        assert all(set(panels[arm][load]) == set(recorded) for arm in ARMS)
        computed[load] = {}
        for key in recorded:
            a, aa, candidate = [panels[arm][load][key] for arm in ARMS]
            assert all(type(value) in (float, int) and math.isfinite(value) and value > 0
                       for value in (a, aa, candidate))
            control = max(a, aa) if key in HIGHER else min(a, aa)
            gain = (candidate - control if key in HIGHER else control - candidate) / control
            assert type(recorded[key]) in (float, int)
            assert math.isclose(recorded[key], gain, rel_tol=1e-12, abs_tol=1e-12)
            computed[load][key] = gain
    return computed


def _load_diagnostics(stage, observed, mixed_path):
    """Rebuild the diagnostic-only records without using their flags to qualify."""
    diagnostics = stage["load_diagnostics"]
    assert set(diagnostics) == set(LOADS)
    winners = []
    for load in ("2", "4", "8", "16", "aggregate", "quality"):
        ordered = []
        nonnegative = improved = True
        for timing, gains in zip(stage["timings"], observed, strict=True):
            values = gains[load]
            nonnegative &= min(values.values()) >= 0
            improved &= max(values.values()) > 0
            signed = {key: value if key in HIGHER else -value for key, value in values.items()}
            ordered.append({"order": timing["order"], "seed": timing["seed"], "change": signed})
        applicable = stage["trial"] > 1 and load == "quality"
        satisfied = not applicable or mixed_path
        win = stage["matched"] and nonnegative and improved and satisfied
        expected = {
            "orders": ordered,
            "all_seven_nonregressing": nonnegative,
            "strictly_improved_in_both": improved,
            "mixed_path_required": applicable,
            "mixed_path_satisfied": satisfied,
            "win": win,
            "diagnostic_only": True,
        }
        assert set(diagnostics[load]) == set(expected)
        for key in expected.keys() - {"orders"}:
            assert diagnostics[load][key] is expected[key]
        for first, second in zip(diagnostics[load]["orders"], ordered, strict=True):
            assert first == second and all(type(v) in (int, float) for v in first["change"].values())
        if win:
            winners.append(load)
    assert stage["load_wins"] == winners


def _stagger(stage):
    plan = stage["strategy"]
    cohort, bins = "cohort" in plan, "bins" in plan
    if cohort:
        assert type(plan["cohort"]) is int and plan["cohort"] == 7
        assert not {"lead", "short", "bins"}.intersection(plan) and plan["triple"] == 0
    receipt = stage["direct_stagger"]
    assert set(receipt) == {"controls", "nominated", "confirmation", "deferrals"}
    assert len(receipt["controls"]) == len(receipt["nominated"]) == 2
    assert receipt["deferrals"] == ([[0, 0]] * 3 if cohort else [])
    assert all(type(n) is int for pair in receipt["deferrals"] for n in pair)
    reference = receipt["controls"][0]["digest"]
    assert re.fullmatch(r"[a-f0-9]{64}", reference)
    for i, row in enumerate([*receipt["controls"], *receipt["nominated"], receipt["confirmation"]]):
        fields = {"split", "first_ms", "elapsed", "digest", "short_calls", "pairs"}
        if i >= 2 and (bins or cohort):
            key = "moves" if bins else "deferred"
            fields.add(key)
            assert type(row[key]) is int and row[key] == 1
        assert set(row) == fields and row["digest"] == reference
        assert type(row["split"]) is int and row["split"] == 7
        expected = 6 if i >= 2 and cohort else 5
        assert type(row["pairs"]) is int and row["pairs"] == expected
        batches = 16 - expected if i >= 2 else 0
        assert type(row["short_calls"]) is int and 39 * batches <= row["short_calls"] <= 40 * batches
        ttft, elapsed = row["first_ms"], row["elapsed"]
        assert type(elapsed) in (int, float) and 0 < elapsed < 120000
        assert type(ttft) is list and len(ttft) == 16 and ttft == sorted(ttft)
        assert all(type(value) in (int, float) and 0 < value <= elapsed for value in ttft)


def _counts(stage, order, index, evolved, lead):
    assert set(order["arrivals"]) == set(ARMS)
    for arm in ARMS:
        quality = order["arrivals"][arm]["quality"]
        assert (quality["waves"], quality["requests"]) == (2, 18)
        cohort = arm == "B" and "cohort" in stage["strategy"]
        assert quality["cohort_enabled"] is cohort
        deferred, limits = quality["cohort_deferrals_by_wave"], quality["cohort_capacity_bound_by_wave"]
        assert type(deferred) is type(limits) is list and len(deferred) == len(limits) == 2
        assert all(type(x) is type(y) is int and 0 <= x <= y for x, y in zip(deferred, limits, strict=True))
        assert limits[0] <= 2 and limits[1] == 0 and (cohort or not any(limits))
        assert sum(deferred) == quality["cohort_deferrals"] and sum(limits) == quality["cohort_capacity_bound"]
        if arm == "B":
            assert stage["cohort_deferrals_by_order_and_wave"][index] == deferred
            assert stage["cohort_capacity_bound_by_order_and_wave"][index] == limits
        enabled = arm == "B" and "bins" in stage["strategy"]
        assert quality["bin_enabled"] is enabled
        moved, bounds = quality["bin_moves_by_wave"], quality["bin_capacity_bound_by_wave"]
        assert type(moved) is type(bounds) is list and len(moved) == len(bounds) == 2
        assert all(type(a) is type(b) is int and 0 <= a <= b for a, b in zip(moved, bounds, strict=True))
        assert bounds[0] <= 4 and bounds[1] == 0
        assert enabled or not any(bounds)
        assert sum(moved) == quality["bin_moves"] and sum(bounds) == quality["bin_capacity_bound"]
        for load in ("2", "4", "8", "16", "aggregate"):
            copy = order["arrivals"][arm][load]
            assert copy["bin_capacity_bound"] == copy["bin_moves"] == 0
            assert copy["cohort_capacity_bound"] == copy["cohort_deferrals"] == 0
        if arm == "B":
            assert stage["bin_moves_by_order_and_wave"][index] == moved
            assert stage["bin_capacity_bound_by_order_and_wave"][index] == bounds
        short, uses = (quality[key] for key in ("short_mmq_calls_by_wave", "lead_uses_by_wave"))
        for vector, total_key in ((short, "short_mmq_calls"), (uses, "lead_uses")):
            assert type(vector) is list and len(vector) == 2
            assert all(type(value) is int and value >= 0 for value in vector)
            assert sum(vector) == quality[total_key]
        assert short[0] <= 40 * 16 and short[1] <= 40 * 2
        if arm != "B" or not evolved:
            assert not any(short) and not any(uses)
    candidate = order["arrivals"]["B"]["quality"]
    short = candidate["short_mmq_calls_by_wave"]
    assert stage["short_mmq_calls_by_order_and_wave"][index] == short
    uses = candidate["lead_uses_by_wave"]
    if lead:
        pending = 5 if lead == 2 else 2
        assert uses[0] <= 16 // pending and uses[1] <= 2 // pending
        assert stage["lead_uses_by_order"][index] == sum(uses)
        assert stage["lead_uses_by_order_and_wave"][index] == uses
    else:
        assert not any(uses)
    lead_inactive = lead != 0 and not (uses[0] if lead == 3 else sum(uses))
    return lead_inactive, evolved and not all(short)


def _rendezvous(stage, order, index, evolved):
    observed = stage["prefill_rendezvous"][index]
    assert set(observed) == set(ARMS)
    waits_at_one = stage["strategy"].get("gather_map", [0])[0]
    for arm in ARMS:
        expected = evolved if arm != "B" else waits_at_one == 0
        arrivals = order["arrivals"][arm]
        copy, quality = (arrivals[key] for key in ("aggregate", "quality"))
        row = observed[arm]
        checks, waits, caught = (copy[key] for key in PAIR_COUNTS)
        warmup, maximum = copy["pair_warmup_max_us"], copy["pair_max_us"]
        assert all(type(count) is int for count in (checks, waits, caught, warmup, maximum))
        assert 0 <= caught <= waits <= checks <= copy["groups"]
        assert 0 <= warmup <= maximum <= 2000 and (waits or maximum == warmup)
        assert not caught or maximum > 0
        assert all(quality[key] == 0 for key in PAIR_COUNTS)
        for key in PAIR_COUNTS:
            assert sum(arrivals[width][key] for width in ("2", "4", "8", "16")) == copy[key]
        assert row["enabled"] is expected
        assert row == {
            "enabled": expected,
            **{key: copy[key] for key in PAIR_COUNTS},
            "pair_warmup_max_us": warmup,
            "pair_max_us": maximum,
        }
        assert copy["rendezvous_enabled"] is expected
        assert expected or (checks, waits, caught, warmup, maximum) == (0, 0, 0, 0, 0)


def _odd_rendezvous(stage, order, index, evolved):
    observed = stage["odd_prefill_rendezvous"][index]
    assert set(observed) == set(ARMS)
    adaptive_wait = any(stage["strategy"].get("gather_map", ()))
    for arm in ARMS:
        expected = evolved and arm == "B" and not adaptive_wait
        arrivals = order["arrivals"][arm]
        copy, mixed = (arrivals[key] for key in ("aggregate", "quality"))
        row = observed[arm]
        fields = (*ODD_COUNTS, *ODD_COVERAGE, "odd_warmup_max_us", "odd_max_us")
        checks, waits, caught, eligible, catchable, warmup, maximum = (copy[key] for key in fields)
        assert all(type(copy[key]) is int for key in fields)
        assert 0 <= caught <= waits <= checks <= eligible <= copy["groups"]
        assert caught <= catchable <= eligible and catchable <= copy["streamed"]
        assert 0 <= warmup <= maximum <= 2000 and (waits or maximum == warmup)
        assert not caught or maximum > 0
        for key in (*ODD_COUNTS, *ODD_COVERAGE):
            assert mixed[key] == 0
            assert sum(arrivals[width][key] for width in ("2", "4", "8", "16")) == copy[key]
        assert arrivals["2"]["odd_eligible_groups"] == 0
        assert row["enabled"] is copy["odd_enabled"] is expected
        assert row == {"enabled": expected, **{key: copy[key] for key in fields}}
        assert expected or all(copy[key] == 0 for key in fields)


def _width_two(order, evolved):
    assert set(order["width_two"]) == set(ARMS)
    for arm in ARMS:
        traced = evolved and arm == "B"
        recorded = order["arrivals"][arm]["width_two"]
        report = order["width_two"][arm]
        assert set(recorded) == set(report) == {"copy", "quality"}
        for panel, expected in (("copy", 4), ("quality", 1)):
            waves = recorded[panel]
            assert len(waves) == expected
            rows, wave_milliseconds = [], []
            firsts, seconds, paired = [], [], 0
            for wave in waves:
                groups, requests = (wave[key] for key in ("groups", "requests"))
                assert 1 <= len(groups) <= 2 and len(requests) == 2
                assert sum(group["initial"] + group["streamed"] for group in groups) == 2
                for group in groups:
                    n, streamed, first, second = (
                        group[key] for key in ("initial", "streamed", "first_us", "second_us")
                    )
                    assert type(n) is type(streamed) is int and n >= 1 and streamed >= 0
                    if traced:
                        assert type(first) is type(second) is int and 0 <= first < 2**53
                        if n + streamed == 2:
                            assert max(1, first) <= second < 2**53
                            firsts.append(first)
                            seconds.append(second)
                        else:
                            assert second == 0
                    else:
                        assert first is second is None
                paired += len(groups) == 1
                assert all(0 < row["ttft_ms"] <= row["latency_ms"] < math.inf
                           and type(row["completion_tokens"]) is int and row["completion_tokens"] > 0
                           for row in requests)
                wave_milliseconds.append(max(row["latency_ms"] for row in requests))
                rows.extend(requests)
            seconds_total = math.fsum(wave_milliseconds) / 1000
            metrics = {
                "output_tps": sum(row["completion_tokens"] for row in rows) / seconds_total,
                "requests_per_s": len(rows) / seconds_total,
                "per_user_tps": median(1000 * row["completion_tokens"] / row["latency_ms"] for row in rows),
            }
            for key in ("ttft", "latency"):
                samples = sorted(row[key + "_ms"] for row in rows)
                metrics[key + "_p50_ms"] = median(samples)
                metrics[key + "_p95_ms"] = samples[math.ceil(.95 * len(samples)) - 1]
            assert report[panel] == {
                "metrics": metrics,
                "waves": expected,
                "one_group_waves": paired,
                "two_group_waves": expected - paired,
                "first_us": firsts,
                "second_us": seconds,
                "first_to_second_us": [second - first for first, second in zip(firsts, seconds, strict=True)],
            }
            if panel == "copy":
                assert metrics == order["per_load"][arm]["2"]


def _dual_loss(previous):
    counts = [0, 0]
    losses = [[0., 0.], [0., 0.]]
    for stage in reversed(previous):
        if not stage["matched"]:
            continue
        mode = stage["strategy"]["burst"]
        counts[mode] += 1
        orders = []
        for order in stage["timings"]:
            rows = {name: loads["2"] for name, loads in order["per_load"].items()}
            b, a, aa = (rows[name] for name in ("B", "A", "AA"))
            orders.append([
                round(-math.log(b["ttft_p95_ms"] / min(a["ttft_p95_ms"], aa["ttft_p95_ms"])), 9),
                round(math.log(b["output_tps"] / max(a["output_tps"], aa["output_tps"])), 9),
            ])
        for index, observed in enumerate(zip(*orders, strict=True)):
            losses[mode][index] += min(math.log(1.20), max(0., -max(observed)))
    return [[round(value / (count + 4), 9) for value in row]
            for count, row in zip(counts, losses, strict=True)]


def _reasons(order, gains, learned, evolved, inactive, mismatch):
    label = ",".join(order)
    lead_inactive, short_inactive = inactive
    reasons = []
    if lead_inactive:
        reasons.append(f"{label}: inactive mixed lead dispatch")
    if short_inactive:
        reasons.append(f"{label}: inactive short MMQ dispatch")
    if mismatch:
        reasons.append(f"{label}: answer digests, tokens or finish reasons differ")
    for load in LOADS:
        keys = LOWER + HIGHER if load == "quality" else HIGHER + LOWER
        reasons.extend(f"{label}: {load} {key} regressed" for key in keys if gains[load][key] < 0)
    if not any(value > .01 for load in LOADS if load != "quality" for value in gains[load].values()):
        reasons.append(f"{label}: no measured performance gain exceeds 1%")
    speed = gains["aggregate"]["output_tps"]
    if speed <= .01:
        reasons.append(f"{label}: aggregate output_tps gain does not exceed 1%")
    elif speed <= learned:
        reasons.append(f"{label}: aggregate output_tps does not clear the learned gain guard")
    if evolved and speed <= .02:
        reasons.append(f"{label}: aggregate output_tps gain does not exceed the 2% TTFT trial floor")
    if evolved and gains["aggregate"]["ttft_p50_ms"] <= .01:
        reasons.append(f"{label}: aggregate median TTFT improvement does not exceed 1%")
    return reasons


def _row(i, stage, learned):
    evolved = i > 0
    assert stage["parent"] == ("G1" if evolved else "original")
    assert stage["trial"] == i + 1 and stage["g2_attempt"] == (i or None)
    assert stage["from_bundle"] == BUNDLES[i]
    assert stage["answers_correct"] == 636 and stage["mixed_answers_correct"] == 108
    assert 0 < stage["max_perplexity_ratio_upper"] < 1.005
    assert stage["training_rows"] == 90 * (i + 1)
    floor = max(.02 if evolved else .01, learned)
    assert math.isclose(stage["learned_floor"], learned, rel_tol=1e-12)
    assert math.isclose(stage["output_floor"], floor, rel_tol=1e-12)
    enforced = {"output_tps": stage["output_floor"]}
    if evolved:
        enforced["ttft_p50_ms"] = .01
        assert stage["selection"] == "adaptive_search"
        assert stage["dual_layout"] is True
        assert "cohort" not in stage["strategy"]
        _stagger(stage)
        assert type(stage["strategy"]["stripe"]) is int and stage["strategy"]["stripe"] == 0
        mapping = stage["strategy"]["stripe_map"]
        assert type(mapping) is list and len(mapping) == 3 and any(mapping)
        assert all(type(value) is int and value in (0, 8, 16, 32) for value in mapping)
        counts = stage["mapped_probe_counts"]
        assert counts == sorted(counts) and 2 in counts and len(counts) == stage["unique_direct_candidates"]
        assert all(type(n) is int and n == 2 for n in counts) and sum(counts) == stage["direct_probes"] - 2
        moved = stage["nominated_bin_moves"]
        assert moved == ([[1, 1]] * 3 if "bins" in stage["strategy"] else [])
        assert all(type(n) is int for pair in moved for n in pair)
        selected = {str(width) for width, v in zip((2, 4, 8), mapping, strict=True) if v}
        for timing in stage["timings"]:
            for arm in ARMS:
                totals = timing["arrivals"][arm]
                for load in LOADS:
                    assert ("stripe_calls" in totals[load]) is (arm == "B")
                    if arm == "B":
                        values = totals[load]["stripe_calls"]
                        assert set(values) == selected and all(type(v) is int and v >= 0 for v in values.values())
                        if load in selected:
                            assert values[load] > 0
                        if load.isdigit():
                            assert all(not delta for width, delta in values.items() if int(width) > int(load))
                if arm == "B":
                    for width in selected:
                        assert sum(totals[w]["stripe_calls"][width] for w in ("2", "4", "8", "16")) == (
                            totals["aggregate"]["stripe_calls"][width]
                        )
    assert stage["enforced_floors"] == enforced
    lead = stage["strategy"].get("lead", 0)
    assert type(lead) is int and lead in (0, 1, 2, 3) and (evolved or lead == 0)
    if "bins" in stage["strategy"]:
        plan = stage["strategy"]
        assert evolved and type(plan["bins"]) is int and plan["bins"] == 1
        assert "lead" not in plan and "short" not in plan and plan["triple"] == 0
    if not evolved:
        assert "cohort" not in stage["strategy"] and "direct_stagger" not in stage
    deferred = stage["cohort_deferrals_by_order_and_wave"]
    assert len(deferred) == len(stage["cohort_capacity_bound_by_order_and_wave"]) == 2
    assert stage["cohort_observed_in_both_orders"] is all(waves[0] > 0 for waves in deferred)
    assert len(stage["bin_moves_by_order_and_wave"]) == len(stage["bin_capacity_bound_by_order_and_wave"]) == 2
    assert len(stage["short_mmq_calls_by_order_and_wave"]) == 2
    if lead:
        assert len(stage["lead_uses_by_order"]) == len(stage["lead_uses_by_order_and_wave"]) == 2
    assert len(stage["timings"]) == 2
    assert len(stage["prefill_rendezvous"]) == 2
    assert len(stage["odd_prefill_rendezvous"]) == 2
    assert [row["order"] for row in stage["timings"]] == list(ORDERS)
    assert [row["seed"] for row in stage["timings"]] == [44021, 44117]
    panels = []
    reasons = []
    mismatches = []
    capacity = []
    capacity_passed = True
    spread = 0.
    observed = []
    mixed_path = True
    for index, order in enumerate(stage["timings"]):
        gains = _gains(order)
        inactive = _counts(stage, order, index, evolved, lead)
        observed.append(gains)
        mixed_path &= not any(inactive)
        _rendezvous(stage, order, index, evolved)
        _odd_rendezvous(stage, order, index, evolved)
        _width_two(order, evolved)
        label = ",".join(order["order"])
        mismatch = f"{label}: answer digests, tokens or finish reasons differ" in stage["reasons"]
        mismatches.append(mismatch)
        reasons.extend(_reasons(order["order"], gains, learned, evolved, inactive, mismatch))
        a, aa = (order["per_load"][arm]["aggregate"]["output_tps"] for arm in ARMS[:2])
        spread = max(spread, abs(a - aa) / max(a, aa))
        quality = {arm: order["per_load"][arm]["quality"] for arm in ARMS}
        capacity.append([round(math.log(quality["B"][key] / max(quality[a][key] for a in ARMS[:2])), 9)
                         for key in HIGHER])
        capacity_passed &= all(gains["quality"][key] >= 0 for key in HIGHER)
        recorded = order["relative_gains"]
        cells = []
        for load in ("aggregate", "quality"):
            cells.extend((recorded[load]["output_tps"], -recorded[load]["ttft_p50_ms"]))
        panels.append(cells)
    assert stage["matched"] is (not any(mismatches))
    _load_diagnostics(stage, observed, mixed_path)
    assert stage["mixed_capacity_passed"] is capacity_passed
    if evolved:
        assert stage["mixed_capacity_log_gains"] == (capacity if stage["matched"] else None)
    assert stage["reasons"] == reasons
    assert stage["qualified"] is (not reasons)
    cells = [" / ".join(f"{change:+.2%}" for change in pair) for pair in zip(*panels, strict=True)]
    return cells, spread


def test_mixed_retained_numbers_and_vetoes():
    raw = (ROOT / RESULTS).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == RESULTS_SHA256
    study = json.loads(raw)
    assert study["schema"] == "ironmule.paired.study.v9"
    assert study["model"] == "Qwen3.5-35B-A3B-Q4_K_M"
    assert study["hardware"]["gpu"] == "NVIDIA RTX A6000"
    runtime = study["runtime"]
    assert runtime["mixed_cuda"] == "short-mmq-v1"
    assert runtime["mixed_policy"] == "short-prefill-v2"
    assert runtime["mixed_lead"] == "staggered-split-v3"
    assert runtime["stream_dispatch"] == "native-first-v1"
    assert runtime["prefill_rendezvous"] == "first-long-v1"
    assert runtime["dual_dispatch"] == "paired-first-v1"
    assert runtime["parity_dispatch"] == "odd-first-v1"
    assert runtime["load_dispatch"] == "load-aware-v1"
    assert runtime["stagger_dispatch"] == "observed-split-v2"
    assert type(runtime["stagger_prefix"]) is int and runtime["stagger_prefix"] == 7
    assert runtime["load_advice"]["source"] == "e1f49b3ce2efce324028821cfec9342e24010bc89146a65d2790f6a53ac93714"
    assert runtime["stagger_feedback"] == {"source": runtime["load_advice"]["source"], "mismatches": 12, "split": 7}
    assert set(runtime["load_advice"]) == {"source", "loads"}
    assert runtime["load_advice"]["loads"] == {
        "8": {"stripe": 8, "packed": 0, "burst": 1},
        "16": {"stripe": 0, "packed": 0, "burst": 1},
    }
    assert all(type(n) is int for row in runtime["load_advice"]["loads"].values() for n in row.values())
    assert study["controls"] == ["A", "AA"] and study["candidate"] == "B"
    assert study["import_authorized"] is False
    assert study["mixed_throughput_protected"] is True
    assert study["mixed_metric_keys"] == list(LOWER + HIGHER)
    assert study["mixed_capacity_metric_keys"] == list(HIGHER)
    trials = study["comparisons"]
    assert 1 <= len(trials) <= len(BUNDLES)
    assert study["answers_checked"] == 636 * len(trials)
    rows, spreads = [], []
    vetoes = promotions = 0
    for i, stage in enumerate(trials):
        if i:
            assert trials[0]["qualified"] is True and all(prev["qualified"] is False for prev in trials[1:i])
            assert stage["paired_width_two_loss_correction"] == _dual_loss(trials[1:i])
        p75 = sorted(spreads)[math.ceil(.75 * i) - 1] if i else 0
        learned = max(.01, p75) + .02 * (vetoes / (i + 4))
        cells, spread = _row(i, stage, learned)
        label = f"Trial {i} vs. G1" if i else "G1 vs. original"
        rows.append("| " + " | ".join([label, *cells]) + " |")
        spreads.append(spread)
        promotions += int(stage["qualified"])
        vetoes += int(not stage["qualified"])
        assert stage["generation_after"] == promotions
    assert study["promotions"] == promotions
    assert type(study["audit_verified"]) is bool
    assert study["rollback_verified"] is (study["audit_verified"] and promotions > 0)
    _assert_table(study_history(ROOT), rows, readme=True)
    _assert_table((ROOT / "docs/LAB.md").read_text(), rows)
