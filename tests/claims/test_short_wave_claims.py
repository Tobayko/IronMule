"""Recompute the two-request diagnosis and service gates from the public studies."""

import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median

from measurement_archive import study_history

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "lab/portable_gpu/results"
HISTORY = RESULTS / "rtx-a6000-short-history-20261222.json"
PANELS = RESULTS / "rtx-a6000-short-20261222.json"
SERVICE = RESULTS / "rtx-a6000-short-35b-20261222.json"
SEEDS = [44021, 44117]
ORDERS = [["A", "B", "AA"], ["B", "A", "AA"]]
HIGHER = ("output_tps", "per_user_tps", "requests_per_s")
LOWER = ("ttft_p50_ms", "ttft_p95_ms", "latency_p50_ms", "latency_p95_ms")
COPY_COUNTS = {"2": 8, "4": 16, "8": 32, "16": 32}
COPY_WIDTHS = [2, 2, 4, 4, 8, 8, 16, 16, 8, 8, 4, 4, 2, 2]
BASE = {"tile": 0, "stripe": 0, "burst": 0, "gather": 0, "rows": 2, "graph": 0, "triple": 0, "packed": 0, "ordered": 0}


def _positive(values, count):
    assert len(values) == count
    assert all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in values)


def test_short_wave_diagnosis_is_pinned_to_six_failed_successors():
    raw = HISTORY.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "8145000398b8f566cca07fa8686288275e4563f869356ef098c54152bba168d9"
    history = json.loads(raw)
    assert history["statistic"] == "ttft_ms" and history["lengths"] == [55, 26] and history["orders"] == ORDERS
    assert len({h["archive_sha256"] for h in history["history"]}) == 2
    losses = []
    for study, label in zip(history["history"], ("j8", "dual"), strict=True):
        source = (RESULTS / f"rtx-a6000-{label}-35b-20261222.json").read_bytes()
        assert hashlib.sha256(source).hexdigest() == study["record_sha256"]
        record = json.loads(source)
        assert record["artifact"] == study["archive_sha256"] and record["seeds"] == SEEDS
        assert [row["status"] for row in record["trials"]] == ["passed", "veto", "veto", "veto"]
        assert len(study["measurements"]) == 6
        for i, row in enumerate(study["measurements"]):
            assert (row["trial"], row["seed"]) == (1 + i // 2, SEEDS[i % 2])
            arms = row["timings"]
            assert list(arms) == ORDERS[i % 2]
            for pair in arms.values():
                _positive(pair, 2)
            assert arms["B"][0] < arms["B"][1]
            losses.append(median(arms["B"]) / min(median(arms["A"]), median(arms["AA"])) - 1)
    assert len(losses) == 12 and min(losses) > 0 and round(100 * median(losses), 2) == 3.66


def test_each_isolated_panel_needs_every_comparison_on_its_own_host():
    panels = json.loads(PANELS.read_bytes())
    assert [p["receipt"] for p in panels] == [
        "a1262a08aeb33060ba8f726ad9394f4a21215177de7c514373a093c2c4729d50",
        "37ad9962c9884fef2523b1641cee6eb5b0b2d95702312602409a69d5c9e793e8",
        "54c19483cda6b36e523b3b1a6a9e4f242821be008bbc4c76747e8fed6ff7997b",
        "627ab68868f56c5c18d8c689269ab6977a328c3eef4c7fd6855631c08359e2d1",
    ]
    previous = json.loads((RESULTS / "rtx-a6000-dual-20261222.json").read_bytes())
    assert len({p["receipt"] for p in previous + panels}) == len(panels) + 2
    for i, panel in enumerate(panels):
        mode = ("fixed-k", "fixed-pair")[i % 2]
        assert panel["tile"] == (8, 16)[i % 2] and panel["arms"] == ["stock", mode]
        assert panel["build"] == previous[i % 2]["build"]
        assert panel["prompt_rows"] == previous[i % 2]["prompt_rows"]
        assert panel["hardware"] == panels[i - i % 2]["hardware"]
        assert set(panel["hardware"]) == {"gpu", "cc", "vram_mib", "driver", "cpu"}
        assert panel["hardware"]["gpu"] == "NVIDIA RTX A6000" and panel["hardware"]["cc"] == "8.6"
        assert panel["hardware"]["vram_mib"] > 44000 and re.fullmatch("[0-9a-f]{64}", panel["receipt"])
        assert panel["serving_authorized"] is panel["http_comparison"] is False
        assert panel["distributions"] == "synthetic" and panel["unit"] == "us"
        assert (panel["warmups"], panel["replays"], panel["blocks"]) == (8, 41, 3)
        assert panel["orders"] == ORDERS and panel["columns"] == ORDERS[0]
        assert panel["checked_values_per_arm"] == sum(panel["prompt_rows"]) * 8 * 512 * 3
        rows = panel["medians"][mode]
        assert len(rows) == 18 * len(panel["prompt_rows"])
        for row in rows:
            _positive(row, 3)
        gains = [1 - b / min(a, aa) for a, b, aa in rows]
        expected = {"wins": sum(g > 0 for g in gains), "losses": sum(g < 0 for g in gains), "ties": gains.count(0),
                    "best": max(gains), "worst": min(gains), "median": median(gains)}
        assert panel["summary"] == {mode: expected}
        assert min(gains) > 0 and panel["isolated_pick"] == mode


def _check_times(times, candidate):
    for row, width in zip(times, (26, 55), strict=True):
        assert all(type(n) is int for n in row)
        assert len(row) == 3 and row[0] == width and 0 < row[1] <= row[2] < 120_000_000_000
    if candidate:
        assert times[0][1] < times[1][1]


def _check_probes(trial):
    probes, strategy = trial["short_probes"], trial["strategy"]
    plans = [p["plan"] for p in probes]
    anchor = dict(BASE, stripe=8)
    assert plans[:5] == [BASE, anchor, dict(anchor, stripe=32), dict(anchor, burst=1), dict(anchor, packed=1)]
    # Discovery is bracketed by the parent. Finalists must have been observed
    # before the second parent control and repeated after it.
    boundary = plans.index(BASE, 1)
    assert 5 <= boundary <= 9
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
        assert plan == BASE or plan["stripe"] in (8, 32) and plan["burst"] in (0, 1) and plan["packed"] in (0, 1)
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


def _check_metrics(panel):
    # Rebuild elapsed seconds and total token counts from each disjoint part.
    # Neither the throughput nor the median of mixed requests is a mean of wave rates.
    assert set(panel) == {*COPY_COUNTS, "aggregate", "mixed", "first16", "last2"}
    tail = panel["last2"]
    for load, row in panel.items():
        extra = {"55_ttft_ms", "26_ttft_ms", "55_latency_ms", "26_latency_ms"} if load == "last2" else set()
        assert row.keys() == set(HIGHER + LOWER) | extra
        for values in row.values():
            _positive(values, 3)
        for i in range(3):
            for percentile in (50, 95):
                assert row[f"ttft_p{percentile}_ms"][i] <= row[f"latency_p{percentile}_ms"][i]
            for field in ("ttft", "latency"):
                assert row[f"{field}_p50_ms"][i] <= row[f"{field}_p95_ms"][i]
    for i in range(3):
        for field in ("ttft", "latency"):
            pair = [tail[f"{length}_{field}_ms"][i] for length in (55, 26)]
            assert tail[f"{field}_p50_ms"][i] == median(pair)
            key = f"{field}_p95_ms"
            assert tail[key][i] == max(pair)
            assert panel["mixed"][key][i] == max(panel["first16"][key][i], max(pair))
        assert all(tail[f"{n}_ttft_ms"][i] <= tail[f"{n}_latency_ms"][i] for n in (55, 26))
        assert math.isclose(tail["requests_per_s"][i], 2000 / tail["latency_p95_ms"][i], rel_tol=1e-12)
        for load, parts in (("aggregate", COPY_COUNTS), ("mixed", {"first16": 16, "last2": 2})):
            seconds = {k: n / panel[k]["requests_per_s"][i] for k, n in parts.items()}
            tokens = [dt * panel[k]["output_tps"][i] for k, dt in seconds.items()]
            assert all(math.isclose(v, round(v), rel_tol=1e-12) for v in tokens)
            elapsed = sum(seconds.values())
            assert math.isclose(panel[load]["requests_per_s"][i], sum(parts.values()) / elapsed, rel_tol=1e-12)
            assert math.isclose(panel[load]["output_tps"][i], sum(tokens) / elapsed, rel_tol=1e-12)


def _check_order(trial, index, panel):
    _check_metrics(panel)
    label = ",".join(ORDERS[index])
    reasons = {s.removeprefix(label + ": ") for s in trial["reasons"] if s.startswith(label + ": ")}
    if "answer digests, tokens or finish reasons differ" not in reasons:
        for load, n in {**COPY_COUNTS, "first16": 16, "last2": 2}.items():
            row = panel[load]
            assert len({round(n * rate / requests) for rate, requests in
                        zip(row["output_tps"], row["requests_per_s"], strict=True)}) == 1
    for load in (*COPY_COUNTS, "aggregate", "mixed"):
        for key, (a, b, aa) in panel[load].items():
            regression = b < max(a, aa) if key in HIGHER else b > min(a, aa)
            name = "quality" if load == "mixed" else load
            assert (f"{name} {key} regressed" in reasons) == regression
    a, b, aa = panel["aggregate"]["output_tps"]
    gain = (b - max(a, aa)) / max(a, aa)
    assert ("aggregate output_tps gain does not exceed 1%" in reasons) == (gain <= .01)
    assert ("aggregate output_tps does not clear the learned gain guard" in reasons) == (
        .01 < gain <= trial["minimum_gain"])
    if trial["parent"] == "original":
        return
    assert ("aggregate output_tps gain does not exceed the 2% TTFT trial floor" in reasons) == (gain <= .02)
    a, b, aa = panel["aggregate"]["ttft_p50_ms"]
    assert ("aggregate median TTFT improvement does not exceed 1%" in reasons) == ((min(a, aa) - b) / min(a, aa) <= .01)
    for field, counts in (("mixed_calls", [16, 2]), ("copy_calls", [w // 2 for w in COPY_WIDTHS])):
        for count, bound in zip(trial[field][index], counts, strict=True):
            assert type(count) is int and 0 <= count <= 39 * bound and count % 39 == 0
            if trial["status"] == "passed" and field == "mixed_calls":
                assert count > 0
    if trial["status"] == "passed":
        assert any(trial["copy_calls"][index])
    initial, final = trial["short_dispatch"][index]
    assert type(initial) is type(final) is int and 0 <= initial <= 8 and 0 <= final <= 1
    if trial["strategy"]["burst"]:
        assert len(trial["regroups"]) == 2
        wide, short = trial["regroups"][index]
        assert type(wide) is type(short) is int and 0 <= wide <= 2 and short == 0
    else:
        assert trial["regroups"] == []
    assert ("inactive short-first dispatch on final two requests" in reasons) == (final == 0)
    tail = panel["last2"]
    assert ("shorter prompt did not receive the first token earlier" in reasons) == (
        final == 1 and tail["26_ttft_ms"][1] >= tail["55_ttft_ms"][1])
    a, b, aa = tail["ttft_p50_ms"]
    assert ("short wave median TTFT did not improve" in reasons) == (b >= min(a, aa))
    a, b, aa = tail["ttft_p95_ms"]
    assert ("short wave maximum TTFT regressed" in reasons) == (b > min(a, aa))


def test_only_fresh_two_order_service_trials_can_change_generation():
    panels = json.loads(PANELS.read_bytes())
    record = json.loads(SERVICE.read_bytes())
    assert len(panels) == 4 and record["panel_receipts"] == [p["receipt"] for p in panels[2:]]
    assert record["hardware"] == panels[-1]["hardware"]
    assert record["matched_vllm"] is record["release_authorized"] is False
    assert record["model"] == "Qwen3.5-35B-A3B Q4_K_M"
    assert record["sha256"] == "3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375"
    assert re.fullmatch("[0-9a-f]{64}", record["artifact"])
    assert record["columns"] == ORDERS[0] and record["orders"] == [",".join(row) for row in ORDERS]
    assert record["probe_columns"] == ["prompt_tokens", "first_ns", "end_ns"] and record["seeds"] == SEEDS
    assert record["copy_schedule"] == [2, 4, 8, 16, 8, 4, 2] and record["repetitions_per_step"] == 2
    trials = record["trials"]
    assert 1 <= len(trials) <= 4 and record["http_answers"] == len(trials) * 636
    assert record["qualified_generations"] == sum(t["status"] == "passed" for t in trials)
    spreads = []
    for i, trial in enumerate(trials):
        assert trial["correct"] == 636
        dispersion = sorted(spreads)[math.ceil(.75 * i) - 1] if spreads else 0
        vetoes = sum(t["status"] == "veto" for t in trials[:i])
        assert trial["minimum_gain"] == max(.01, dispersion) + .02 * (vetoes / (i + 4))
        assert trial["status"] == ("veto" if trial["reasons"] else "passed")
        assert trial["parent"] == ("G1" if i else "original")
        if i:
            assert trials[0]["status"] == "passed" and all(t["status"] == "veto" for t in trials[1:i])
            assert trial["strategy"] not in [t["strategy"] for t in trials[:i]]
            assert all(len(trial[k]) == 2 for k in ("short_dispatch", "mixed_calls", "copy_calls"))
            _check_probes(trial)
        else:
            assert trial["strategy"] is None
        assert len(trial["measurements"]) == 2
        for index, panel in enumerate(trial["measurements"]):
            _check_order(trial, index, panel)
        controls = [p["aggregate"]["output_tps"][::2] for p in trial["measurements"]]
        spreads.append(max(abs(a - aa) / max(a, aa) for a, aa in controls))


def test_readme_distinguishes_service_from_isolated_and_unmatched_results():
    readme = study_history(ROOT)
    sections = re.split(r"^#{1,6} ", readme, flags=re.MULTILINE)
    section = next(s for s in sections if SERVICE.relative_to(ROOT).as_posix() in s)
    text = " ".join(section.replace("*", "").casefold().split())
    assert "no matched vllm run" in text
    assert "isolat" in text and "55" in text and "26" in text
    data = json.loads(SERVICE.read_bytes())
    assert "g1" in text and "g2" in text
    assert str(data["http_answers"]) in re.sub(r"[.,]", "", text)
    if data["qualified_generations"] < 2:
        assert re.search(r"no (?:new )?g2|g2 (?:failed|was not|did not)|g1 remains|kept g1", text)
    if data["qualified_generations"]:
        values = set(re.findall(r"\b\d+[.,]\d{2}\b", text.replace(",", ".")))
        for panel in data["trials"][0]["measurements"]:
            for load in ("aggregate", "mixed"):
                a, b, aa = panel[load]["output_tps"]
                assert {f"{b:.2f}", f"{max(a, aa):.2f}"} <= values


def test_public_pair_counts_match_the_served_waves_and_both_controls():
    waves = json.loads((RESULTS / "rtx-a6000-short-waves-20261222.json").read_bytes())
    summary = json.loads(SERVICE.read_bytes())
    assert waves["source"] == summary["artifact"] == "015cb25f9a715a3d573a4583f808b9576fc74ae2a39fa83b46047ccf3239e85f"
    assert waves["columns"] == ["width", "max_pairs", "observed_pairs", "paired_rows", "initial_group",
                                "first_stream_us", "median_ms", "last_ms", "elapsed_ms"]
    assert waves["arms"] == ORDERS[0] and len(waves["trials"]) == 4
    missed = {4: [], 8: []}
    doc = (ROOT / "docs/KERNEL_PROFILE.md").read_text().split("### Final mixed pair on the 35B service")[1]
    for i, (trial, periods) in enumerate(zip(summary["trials"], waves["trials"], strict=True)):
        for j, (measured, arms) in enumerate(zip(trial["measurements"], periods, strict=True)):
            assert set(arms) == set(waves["arms"])
            for index, key in enumerate(waves["arms"]):
                rows = arms[key]
                assert [r[0] for r in rows] == COPY_WIDTHS + [16, 2]
                for n, (width, maximum, pairs, tokens, initial, first, mid, last, elapsed) in enumerate(rows):
                    assert all(type(v) is int for v in (width, maximum, pairs, tokens, initial))
                    assert 0 <= pairs <= maximum and 0 < initial <= width and 0 < mid <= last <= elapsed
                    assert first is None or type(first) is int and first >= 0
                    if n < len(COPY_WIDTHS):
                        assert maximum == width // 2 and tokens == 298 * pairs
                        if i and key == "B" and width in missed:
                            missed[width].append(pairs < maximum)
                    else:
                        label = "last2" if width == 2 else "first16"
                        assert maximum == (0 if width == 2 else 6)
                        assert measured[label]["ttft_p50_ms"][index] == mid
                        assert measured[label]["ttft_p95_ms"][index] == last
                for load, count in COPY_COUNTS.items():
                    duration = sum(r[-1] for r in rows[:-2] if str(r[0]) == load)
                    assert math.isclose(count * 120000 / duration, measured[load]["output_tps"][index], rel_tol=1e-12)
            if i:
                tail = measured["last2"]
                labels = ("26_ttft_ms", "55_ttft_ms", "ttft_p50_ms", "ttft_p95_ms")
                fields = [f"{tail[k][1]:.2f} / {min(tail[k][::2]):.2f}" for k in labels]
                a, b, aa = measured["mixed"]["output_tps"]
                fields.append(f"{b:.2f} / {max(a, aa):.2f}")
                assert f"| {i} | {'/'.join(ORDERS[j])} | {' | '.join(fields)} |" in doc
    assert {k: (sum(v), len(v)) for k, v in missed.items()} == {4: (17, 24), 8: (22, 24)}
