"""Recompute the V29 FIFO wake claims from the published A6000 records."""
import json
import math
from collections import Counter
from statistics import median

from test_short_wave_claims import (
    COPY_COUNTS,
    COPY_WIDTHS,
    ORDERS,
    RESULTS,
    SEEDS,
    _check_order,
    _check_probes,
    _positive,
)

from lab.portable_gpu import profile_trial, profile_watch

SOURCE = "ceee3981c508381b07a9614354e06df6131105c69d2e67f8df676348a76f0df9"
WIDTHS = COPY_WIDTHS + [16, 2]


def _read(label):
    return json.loads((RESULTS / f"rtx-a6000-{label}-20261222.json").read_bytes())


def test_fresh_isolation_receipts_and_prior_training_costs():
    service, previous = _read("wake-35b"), _read("short-35b")
    old_mmq = [*_read("j8")["runs"], *_read("j8-repeat")["runs"], _read("j8-fixed")]
    dual, short, panels = _read("dual"), _read("short"), _read("wake")
    prior = tuple(p["receipt"] for p in old_mmq + dual + short)
    assert prior == profile_trial.HISTORICAL + profile_trial.PREVIOUS_DUAL + profile_trial.PREVIOUS_SHORT
    assert prior == profile_watch.STALE + profile_watch.V25 + profile_watch.PREVIOUS_SHORT
    assert previous["panel_receipts"] == list(prior[-2:])
    assert service["panel_receipts"] == [p["receipt"] for p in panels] == [
        "57a5097d34c17e1beda2216443e9d06dc9642158bf010fc6502d7cc0edc73ed0",
        "6c07ea397edf1ef7cbb3af10d49bc552653d533527613363cc66501ef073a01a",
    ]
    assert len(set(prior).union(service["panel_receipts"])) == 12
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

    # Rebuild the score from the two control measurements in each *previous*
    # order. Its only purpose here is to rank direct probes.
    history = _read("short-waves")
    assert history["source"] == service["previous"] == previous["artifact"] != SOURCE
    assert service["wake_costs"] == profile_trial.wake_advice(
        profile_trial.WAVES.read_bytes(), profile_trial.SERVICE.read_bytes())
    costs = []
    for trial, orders in zip(previous["trials"][1:], history["trials"][1:], strict=True):
        assert trial["status"] == "veto"
        for width in (4, 8):
            batch = [row for order in orders for row in order["B"][:-2] if row[0] == width]
            assert len(batch) == 8 and sum(r[2] < r[1] and r[5] is not None for r in batch) >= 4
        penalties = []
        for period in trial["measurements"]:
            for load, metric in (("2", "output_tps"), ("mixed", "output_tps"), ("mixed", "ttft_p50_ms"),
                                 ("last2", "ttft_p95_ms")):
                a, b, aa = period[load][metric]
                penalties.append((max(a, aa) / b if metric == "output_tps" else b / min(a, aa)) - 1)
        plan = trial["strategy"]
        costs.append([plan["stripe"], plan["packed"], plan["burst"], round(max(0., *penalties) * 1_000_000)])
    assert costs == service["wake_costs"] == [[8, 0, 0, 66562], [32, 1, 0, 126803], [8, 1, 0, 17068]]


def _check_arm(rows, measured, col, *, original, before_send=False):
    assert [r[0] for r in rows] == WIDTHS
    for i, (width, maximum, pairs, tokens, initial, first, mid, last, elapsed, streamed, joined) in enumerate(rows):
        assert all(type(v) is int for v in (width, maximum, pairs, tokens, initial, streamed, joined))
        assert 1 <= initial <= width and streamed == width - initial
        # First arrival is timed from the initial scan. Pre-send admissions
        # are part of the first group. Later notifications are streamed.
        assert 0 <= joined <= (initial - 1 if before_send else streamed)
        if streamed or joined:
            assert type(first) is int and 0 <= first <= math.ceil(elapsed * 1000)
        else:
            assert first is None
        _positive((mid, last, elapsed), 3)
        assert mid <= last <= elapsed and 0 <= pairs <= maximum
        if original:
            assert not pairs
        if i < len(COPY_WIDTHS):
            assert maximum == width // 2 and tokens == 298 * pairs
            continue
        label = "last2" if width == 2 else "first16"
        assert maximum == (0 if width == 2 else 6)
        assert 52 * pairs <= tokens <= 110 * pairs and tokens % 2 == 0
        assert measured[label]["ttft_p50_ms"][col] == mid
        assert measured[label]["ttft_p95_ms"][col] == last
        assert math.isclose(measured[label]["latency_p95_ms"][col], elapsed, rel_tol=1e-12)
        count = 9 if width == 2 else 62
        assert math.isclose(measured[label]["output_tps"][col], 1000 * count / elapsed, rel_tol=1e-12)
    for load, count in COPY_COUNTS.items():
        copies = [r for r in rows[:-2] if r[0] == int(load)]
        duration = sum(r[8] for r in copies)
        assert math.isclose(measured[load]["output_tps"][col], 120000 * count / duration, rel_tol=1e-12)
        assert math.isclose(measured[load]["requests_per_s"][col], 1000 * count / duration, rel_tol=1e-12)
        # With at most sixteen requests the nearest-rank p95 is the maximum.
        if count <= 16:
            assert measured[load]["ttft_p95_ms"][col] == max(r[7] for r in copies)
            assert math.isclose(measured[load]["latency_p95_ms"][col], max(r[8] for r in copies), rel_tol=1e-12)


def test_http_service_replays_both_orders_against_local_controls():
    service, waves = _read("wake-35b"), _read("wake-waves")
    assert service["artifact"] == waves["source"] == SOURCE and service["wake"] == "fifo-wake-v1"
    assert service["hardware"]["gpu"] == "NVIDIA RTX A6000" and service["hardware"]["cc"] == "8.6"
    assert service["model"] == "Qwen3.5-35B-A3B Q4_K_M"
    assert service["sha256"] == "3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375"
    assert service["release_authorized"] is service["matched_vllm"] is False
    assert service["seeds"] == SEEDS and service["orders"] == [",".join(row) for row in ORDERS]
    assert service["columns"] == waves["arms"] == ORDERS[0]
    assert service["copy_schedule"] == COPY_WIDTHS[::2] and service["repetitions_per_step"] == 2
    assert service["probe_columns"] == ["prompt_tokens", "first_ns", "end_ns"]
    assert waves["columns"] == ["width", "max_pairs", "observed_pairs", "paired_rows", "initial_group",
                                "first_stream_us", "median_ms", "last_ms", "elapsed_ms", "streamed", "notified"]
    trials = service["trials"]
    assert [t["status"] for t in trials] == ["passed", "veto", "veto", "veto"]
    assert service["qualified_generations"] == 1
    assert service["http_answers"] == 2544 == sum(t["correct"] for t in trials)
    spreads, losses = [], Counter()
    for i, (trial, periods) in enumerate(zip(trials, waves["trials"], strict=True)):
        assert trial["correct"] == 636 and trial["parent"] == ("G1" if i else "original")
        assert bool(trial["reasons"]) == bool(i) and len(set(trial["reasons"])) == len(trial["reasons"])
        dispersion = sorted(spreads)[math.ceil(.75 * i) - 1] if i else 0
        assert trial["minimum_gain"] == max(.01, dispersion) + .02 * (max(0, i - 1) / (i + 4))
        if i:
            _check_probes(trial)
            assert trial["strategy"] not in [t["strategy"] for t in trials[:i]]
            assert trial["short_dispatch"] == [[0, 1], [0, 1]]
            assert all(len(trial[k]) == 2 for k in ("wake_joins", "mixed_calls", "copy_calls"))
        else:
            assert trial["strategy"] is None and "wake_joins" not in trial
        assert len(periods) == 2
        for j, (arms, metrics) in enumerate(zip(periods, trial["measurements"], strict=True)):
            assert list(arms) == ORDERS[j]
            _check_order(trial, j, metrics)
            for col, arm in enumerate(waves["arms"]):
                _check_arm(arms[arm], metrics, col, original=not i and arm != "B")
                if not i or arm != "B":
                    assert not any(row[-1] for row in arms[arm])
            if not i:
                continue
            candidate = arms["B"]
            assert trial["copy_calls"][j] == [39 * r[2] for r in candidate[:-2]]
            assert trial["mixed_calls"][j] == [39 * (r[0] - r[2]) for r in candidate[-2:]]
            for load in (*COPY_COUNTS, "aggregate", "mixed", "last2"):
                for metric in ("ttft_p50_ms", "ttft_p95_ms", "output_tps"):
                    a, b, aa = metrics[load][metric]
                    losses[load, metric] += b < max(a, aa) if metric == "output_tps" else b > min(a, aa)
        controls = [p["aggregate"]["output_tps"][::2] for p in trial["measurements"]]
        spreads.append(max(abs(a - aa) / max(a, aa) for a, aa in controls))
    # A faster final median and higher copy totals did not remove the vetoes.
    assert losses["last2", "ttft_p50_ms"] == losses["aggregate", "output_tps"] == 0
    assert losses["last2", "ttft_p95_ms"] == 3
    assert losses["16", "output_tps"] == losses["16", "ttft_p50_ms"] == 6
    assert losses["mixed", "output_tps"] == losses["mixed", "ttft_p50_ms"] == 4


def test_only_actual_notifications_in_the_required_waves_count():
    service, waves, timing = _read("wake-35b"), _read("wake-waves"), _read("wake-timing")
    assert timing["source"] == service["artifact"] == waves["source"] == SOURCE
    observed = Counter()
    for trial, orders, records in zip(service["trials"][1:], waves["trials"][1:], timing["trials"], strict=True):
        for j, (arms, events) in enumerate(zip(orders, records, strict=True)):
            counts = []
            for n, (row, group) in enumerate(zip(arms["B"], events, strict=True)):
                # This study has one command per wave and no secondary drain.
                event, = group
                assert set(event) == {"depth", "drained", "streamed", "first_us", "wake"}
                assert trial["strategy"]["burst"] == event["drained"] == 0
                assert (event["depth"], event["first_us"], event["streamed"]) == (row[4], row[5], row[9])
                marker = event["wake"]
                assert set(marker) == {"sent_us", "frame_us", "joins"}
                sent, frame, joins = marker["sent_us"], marker["frame_us"], marker["joins"]
                assert type(sent) is type(frame) is int and type(joins) is list
                assert 0 <= sent <= frame <= math.ceil(row[7] * 1000) <= math.ceil(row[8] * 1000)
                total, last = 0, sent
                for at, size in joins:
                    assert type(at) is type(size) is int and size > 0
                    assert row[5] is not None and max(last, row[5]) <= at <= frame
                    total += size
                    last = at
                assert total == row[-1] <= row[9]
                counts.append(total)
                observed["waves"] += 1
                observed["active"] += bool(total)
                observed["requests"] += total
                if n < len(COPY_WIDTHS) and row[0] in (4, 8):
                    observed["eligible"] += 1
                    if row[2] < row[1]:
                        observed["missed"] += 1
                        observed["already_queued"] += row[5] < sent
            assert len(counts) == 16 and counts == trial["wake_joins"][j]
            prefix = ",".join(ORDERS[j]) + ": "
            narrow = any(counts[n] for n, width in enumerate(COPY_WIDTHS) if width in (4, 8))
            assert (prefix + "no FIFO wake join at four or eight clients" in trial["reasons"]) == (not narrow)
            assert (prefix + "no FIFO wake join in the mixed group of sixteen" in trial["reasons"]) == (not counts[-2])
            observed["narrow"] += narrow
            observed["mixed16"] += bool(counts[-2])
    assert observed == {"waves": 96, "active": 5, "requests": 12, "eligible": 48, "missed": 31,
                        "already_queued": 30, "narrow": 2, "mixed16": 0}
