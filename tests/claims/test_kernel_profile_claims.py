"""Public A6000 statements must agree with the archived per-wave costs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "lab/portable_gpu/results"


def test_measured_shares_and_limitations():
    doc = (ROOT / "docs/KERNEL_PROFILE.md").read_text()
    readme = (ROOT / "README.md").read_text().split("Where the A6000 spends time on a prompt", 1)[1].split("####", 1)[0]
    data = json.loads((RESULTS / "rtx-a6000-cupti-20261221.json").read_bytes())
    assert data["seeds"] == [44021, 44117]
    assert data["http_comparison"] is data["serving_authorized"] is data["kernel_speedup_measured"] is False
    assert "no new HTTP speedup" in readme and "vLLM" in readme
    assert len(data["waves"]) == 12 and data["selected_width"] == 8
    kernels = answers = 0
    for case, (label, tile) in {
        "copy2": ("Two copy tasks", 16), "copy4": ("Four copy tasks", 16), "mixed16": ("Sixteen mixed", 8),
        "2+14": ("Mixed 2+14", 8), "7+9": ("Mixed 7+9", 8), "tail2": ("Last two mixed", 8),
    }.items():
        shares, compact = [], []
        for seed in data["seeds"]:
            row = data["waves"][f"{seed}-{case}"]
            answers += 2 * row["responses_per_pass"]
            assert row["outside"] == {"count": 0, "duration_ns": 0}
            for phase in row["phases"].values():
                assert sum(phase["families_ns"].values()) == phase["sum_ns"] >= phase["union_ns"] > 0
                assert sum(t["ns"] for t in phase["leading_shapes"]) == phase["leader_ns"]
                kernels += phase["kernels"]
            pre = row["phases"]["prefill"]
            assert f"mul_mat_q<(ggml_type)12, {tile}, false, (ggml_prec)30, true, false>" in pre["leader"]
            shares.append(f'{100 * pre["leader_ns"] / pre["sum_ns"]:.2f}%')
            compact.append(f'{100 * pre["compact_ns"] / pre["sum_ns"]:.3f}%')
            if case == "7+9":
                largest = pre["leading_shapes"][0]
                assert largest["grid"] == [366, 8, 1]
                assert f'{largest["ns"] / 1e6:.2f}' in doc and f'{pre["leader_ns"] / 1e6:.2f}' in doc
        assert f'| {label} | {tile} | {" / ".join(shares)} | {" / ".join(compact)} |' in doc
        if case in ("7+9", "copy4"):
            assert " and ".join(shares) in readme
    assert kernels == data["kernels"] == 369399 and answers == data["checked_responses"] == 224
    for build in data["isolated_builds"].values():
        assert build["gpu_executed"] is build["serving_authorized"] is False
        assert len(set(build["device_code_sha256"].values())) == 3


def test_replay_claims_do_not_imply_equal_gpu_time():
    doc = (ROOT / "docs/KERNEL_PROFILE.md").read_text()
    replay = json.loads((RESULTS / "rtx-a6000-search-replay.json").read_bytes())
    assert replay["equal_gpu_time_verified"] is replay["performance_evidence"] is False
    assert replay["same_order_as_historical_mean"] is True
    assert replay["eligible_count"] == 9
    for k in (1, 2):
        point = next(row for row in replay["curve"] if row["alternatives"] == k)
        for method in ("ranked", "random"):
            assert f'{100 * (1 - point["eligible"][method]["ratio"]):.2f}%' in doc


def test_j8_replication_recompute_each_comparison_against_the_faster_control():
    import statistics

    doc = (ROOT / "docs/KERNEL_PROFILE.md").read_text()
    readme = (ROOT / "README.md").read_text().split("Two CUDA kernels on three RTX A6000 cards", 1)[1].split("####", 1)[0]
    panel = json.loads((RESULTS / "rtx-a6000-j8-20261222.json").read_bytes())
    assert panel["http_comparison"] is panel["serving_authorized"] is False
    assert panel["distributions"] == "synthetic" and panel["replays"] == 41 and panel["warmups"] == 8
    assert panel["checked_values_per_arm"] == sum(panel["prompt_rows"]) * 3 * 8 * 512 == 5996544
    assert panel["orders"] == [["A", "B", "AA"], ["B", "A", "AA"]]
    assert panel["columns"] == ["A", "B", "AA"]
    assert len({r["receipt"] for r in panel["runs"]}) == len(panel["runs"]) == 2
    for i, run in enumerate(panel["runs"]):
        hardware = run["hardware"]
        assert hardware["gpu"] == "NVIDIA RTX A6000" and hardware["cc"] == "8.6"
        assert set(run["medians"]) == {"share-first-k", "direct-writeback"}
        minima = {}
        for variant, samples in run["medians"].items():
            assert len(samples) == 60 and all(0 < t < 1e9 for triple in samples for t in triple)
            saved = [1 - b / min(a, aa) for a, b, aa in samples]
            failed = [(panel["prompt_rows"][j // 6], j % 6) for j, g in enumerate(saved) if g <= 0]
            assert failed == ([(26, k) for k in range(3)] if i == 1 and variant == "share-first-k" else [])
            summary = dict(wins=sum(x > 0 for x in saved), ties=saved.count(0), losses=sum(x < 0 for x in saved),
                           median=statistics.median(saved), worst=min(saved), best=max(saved))
            assert summary == run["summary"][variant]
            minima[variant] = min(saved)
            host = f'EPYC {hardware["cpu"].split()[2]}, {hardware["driver"]}'
            median = f'{100 * summary["median"]:.2f}%'
            worst = f'{100 * summary["worst"]:.2f}%'.replace("-", "−")
            assert f'| {host} | {variant} | {summary["wins"]}/60 | {median} | {worst} |' in doc
            assert median in readme
        assert run["isolated_pick"] == max(minima, key=minima.get)
    assert "120/120" in readme and "kernel time only" in readme and "vLLM" in readme

    follow = json.loads((RESULTS / "rtx-a6000-j8-repeat-20261222.json").read_bytes())
    assert follow["build"] == panel["build"] and follow["prompt_rows"] == panel["prompt_rows"]
    run, = follow["runs"]
    assert run["receipt"] not in {r["receipt"] for r in panel["runs"]}
    for variant, samples in run["medians"].items():
        gains = [1 - b / min(a, aa) for a, b, aa in samples]
        assert len(samples) == 60 and all(0 < t < 1e9 for triple in samples for t in triple)
        assert [j for j, g in enumerate(gains) if g <= 0] == ([21] if variant == "direct-writeback" else [])
        wins = sum(g > 0 for g in gains)
        assert wins == run["summary"][variant]["wins"]
        worst = f"{100 * min(gains):.2f}%".replace("-", "−")
        assert f"| {variant} | {wins}/60 | {100 * statistics.median(gains):.2f}% | {worst} |" in doc
        assert f'{wins + sum(r["summary"][variant]["wins"] for r in panel["runs"])}/180' in readme


def test_fixed_depth_savings_include_every_26_row_measurement():
    import statistics

    doc = (ROOT / "docs/KERNEL_PROFILE.md").read_text()
    readme = (ROOT / "README.md").read_text().split("Faster prompt matrix multiplication", 1)[1].split("####", 1)[0]
    panel = json.loads((RESULTS / "rtx-a6000-j8-fixed-20261222.json").read_bytes())
    original = json.loads((RESULTS / "rtx-a6000-j8-20261222.json").read_bytes())
    for name in ("columns", "prompt_rows", "orders", "capture", "warmups", "replays", "distributions"):
        assert panel[name] == original[name]
    assert panel["http_comparison"] is panel["serving_authorized"] is False
    assert panel["blocks"] == 3 and panel["isolated_pick"] == "fixed-k"
    samples = panel["medians"]["fixed-k"]
    assert len(samples) == 180 and all(0 < t < 1e9 for triple in samples for t in triple)
    saved = [1 - b / min(a, aa) for a, b, aa in samples]
    assert min(saved) > 0
    assert panel["summary"]["fixed-k"] == dict(best=max(saved), worst=min(saved), median=statistics.median(saved),
                                               wins=180, losses=0, ties=0)
    for i, size in enumerate(panel["prompt_rows"]):
        gains = saved[18*i:18*(i+1)]
        assert f"| {size} | 18/18 | {100*statistics.median(gains):.2f}% | {100*min(gains):.2f}% |" in doc
    assert f"{100 * statistics.median(saved):.2f}%" in readme and f"{100 * min(saved):.2f}%" in readme
    assert "180/180" in readme and "isolated CUDA timings" in readme and "vLLM" in readme


def test_fixed_depth_http_record_keeps_both_controls_and_vetoes():
    readme = (ROOT / 'README.md').read_text().split('35B service test with the new CUDA kernel', 1)[1].split('####', 1)[0]
    record = json.loads((RESULTS / 'rtx-a6000-j8-35b-20261222.json').read_bytes())
    assert record['columns'] == ['A', 'B', 'AA'] and record['orders'] == ['A,B,AA', 'B,A,AA']
    assert record['matched_vllm'] is record['release_authorized'] is False
    assert record['qualified_generations'] == 1 and 'vLLM' in readme
    trials = record['trials']
    assert [t['status'] for t in trials] == ['passed'] + ['veto'] * 3
    assert [t['correct'] for t in trials] == [636] * 4
    assert sum(t['correct'] for t in trials) == record['http_answers'] == 2544
    assert trials[0]['parent'] == 'original' and trials[0]['fixed_kernel'] is False
    for t in trials[1:]:
        assert t['parent'] == 'G1' and t['fixed_kernel'] is True
        assert [len(row) for row in t['mixed_host_submissions']] == [2, 2]
        assert all(n > 0 and n % 39 == 0 for row in t['mixed_host_submissions'] for n in row)
        assert any(b < max(a, aa) for row in t['measurements']
                   for load in row.values() for a, b, aa in [load['output_tps']])
    for load in ('aggregate', '4', 'mixed'):
        for row in trials[0]['measurements']:
            a, b, aa = row[load]['output_tps']
            ad, bd, aad = row[load]['ttft_p50_ms']
            assert b > max(a, aa) and bd <= min(ad, aad)
            for value in (b, max(a, aa), bd, min(ad, aad)):
                assert f'{value:.2f}' in readme
            assert f'{100 * (b / max(a, aa) - 1):+.2f}%' in readme
    second = trials[2]['measurements'][1]['mixed']
    a, b, aa = second['output_tps']
    ad, bd, aad = second['ttft_p50_ms']
    assert b < max(a, aa) and bd > min(ad, aad)
    assert f'{max(a, aa):.2f} to {b:.2f} tokens/s' in readme
    assert f'{min(ad, aad):.2f} to {bd:.2f} ms' in readme


def test_dual_screen_medians_and_missed_pairs_are_reproducible():
    import statistics

    panels = json.loads((RESULTS / "rtx-a6000-dual-20261222.json").read_bytes())
    doc = (ROOT / "docs/KERNEL_PROFILE.md").read_text()
    assert [row["tile"] for row in panels] == [8, 16]
    assert panels[0]["hardware"] == panels[1]["hardware"]
    assert panels[0]["receipt"] != panels[1]["receipt"]
    for panel, mode, count in zip(panels, ("fixed-k", "fixed-pair"), (180, 18), strict=True):
        assert panel["orders"] == [["A", "B", "AA"], ["B", "A", "AA"]]
        assert panel["http_comparison"] is panel["serving_authorized"] is False
        assert panel["distributions"] == "synthetic" and panel["replays"] == 41
        assert panel["checked_values_per_arm"] == sum(panel["prompt_rows"]) * 8 * 512 * 3
        assert panel["isolated_pick"] == mode and panel["columns"] == ["A", "B", "AA"]
        savings = [1 - b / min(a, aa) for a, b, aa in panel["medians"][mode]]
        assert len(savings) == count and 0 < min(savings) <= max(savings) < 1
        median = statistics.median(savings)
        assert panel["summary"][mode] == dict(wins=count, losses=0, ties=0, worst=min(savings),
                                               median=median, best=max(savings))
        assert f"| {count}/{count} | {100 * median:.2f}% | {100 * min(savings):.2f}% |" in doc
    records = json.loads((RESULTS / "rtx-a6000-dual-arrivals-20261222.json").read_bytes())
    previous = records.get("previous", records)
    assert previous["reference"] == json.loads((RESULTS / "rtx-a6000-j8-35b-20261222.json").read_bytes())["artifact"]
    mixed = previous["measurements"][1]
    assert mixed["B"]["groups"] == [{"initial": 7, "streamed": 9}]
    assert [mixed[arm]["pairs"] for arm in ("A", "B", "AA")] == [6, 4, 6]
    assert [mixed[arm]["rows"] for arm in ("A", "B", "AA")] == [458, 344, 458]
    assert all(mixed[k]["prompt_lengths"] == mixed["A"]["prompt_lengths"] for k in ("B", "AA"))
    assert mixed["A"]["rows"] - mixed["B"]["rows"] == 2 * (26 + 31)


def test_dual_http_vetoes_use_fresh_g1_and_direct_regroup_has_no_http_credit():
    data = json.loads((RESULTS / "rtx-a6000-dual-35b-20261222.json").read_bytes())
    summary = (ROOT / "README.md").read_text().split("Combined CUDA trial", 1)[1].split("####", 1)[0]
    assert data["matched_vllm"] is data["release_authorized"] is False
    assert data["columns"] == ["A", "B", "AA"] and data["orders"] == ["A,B,AA", "B,A,AA"]
    assert data["qualified_generations"] == 1 and "vLLM" in summary
    first, *attempts = data["trials"]
    assert first["parent"] == "original" and first["status"] == "passed"
    assert first["paired_kernel"] is first["fixed_kernel"] is False
    assert len(attempts) == 3 and sum(x["correct"] for x in data["trials"]) == data["http_answers"] == 2544
    for order in first["measurements"]:
        for workload in ("aggregate", "2", "4", "mixed"):
            a, b, aa = order[workload]["output_tps"]
            ta, tb, taa = order[workload]["ttft_p50_ms"]
            assert b > max(a, aa) and tb <= min(ta, taa)
            for value in (b, max(a, aa), tb):
                assert f"{value:.2f}" in summary
            assert f"{100 * (b / max(a, aa) - 1):+.2f}%" in summary
    for trial in attempts:
        assert trial["parent"] == "G1" and trial["status"] == "veto" and trial["correct"] == 636
        assert trial["paired_kernel"] is trial["fixed_kernel"] is True
        assert trial["minimum"]["output_tps"] >= .02 and trial["minimum"]["ttft_p50_ms"] >= .01
        for field, length in (("mixed_host_submissions", 2), ("copy_host_submissions", 14)):
            assert [len(row) for row in trial[field]] == [length, length]
            assert all(n > 0 and n % 39 == 0 for row in trial[field] for n in row)
        assert trial["strategy"]["burst"] == 0 and trial["regroup_counts"] == []
        assert len(trial["direct_ms"]) == trial["direct_probes"] == 15
        probes = trial["direct_ms"]
        assert sum(p["plan"]["burst"] and not p["plan"]["ordered"] for p in probes) == 2
        for probe in probes:
            assert len(probe["cohorts"]) == 4 and probe["plan"]["gather"] == 0
            assert all(0 < med <= worst <= end <= wall and med <= done <= end
                       for med, worst, done, end, wall in probe["cohorts"])
        for order in trial["measurements"]:
            a, b, aa = order["2"]["output_tps"]
            assert b < max(a, aa)
    for order in attempts[1]["measurements"]:
        a, b, aa = order["mixed"]["ttft_p50_ms"]
        assert b > min(a, aa)
        for value in (order["aggregate"]["output_tps"][1], order["mixed"]["output_tps"][1],
                      max(order["mixed"]["output_tps"][::2])):
            assert f"{value:.2f}" in summary


def test_dense_decode_nomination_matches_both_service_studies_and_capture():
    import hashlib

    data = json.loads((RESULTS / "rtx-a6000-dense-20261222.json").read_bytes())
    doc = (ROOT / "docs/KERNEL_PROFILE.md").read_text().split("### Dense decode at low concurrency")[1]
    target = data["target"]
    misses = []
    assert set(target["studies"]) == {"j8", "dual"}
    for key, digest in target["studies"].items():
        raw = (RESULTS / f"rtx-a6000-{key}-35b-20261222.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
        for trial in json.loads(raw)["trials"][1:]:
            scores = [m["2"]["output_tps"] for m in trial["measurements"]]
            assert trial["status"] == "veto" and len(scores) == 2
            assert any(b < max(a, aa) for a, b, aa in scores)
            misses.extend(b / max(a, aa) - 1 for a, b, aa in scores)
    assert len(misses) == 12 and sum(v < 0 for v in misses) == 10 and "10 of 12" in doc
    assert target["failures"]["2"] == dict(trials=6, orders=10, worst=min(misses))
    capture = json.loads((RESULTS / "rtx-a6000-cupti-20261221.json").read_bytes())
    assert capture["capture_sha256"] == target["capture"] == data["build_manifest"]["trace"]
    for width in (2, 4):
        for seed in capture["seeds"]:
            key = f"{seed}-copy{width}"
            phase = capture["waves"][key]["phases"]["decode"]
            shape = max(phase["leading_shapes"], key=lambda row: row["ns"])
            assert shape["count"] == 320 and shape["grid"] == [4096, 1, 1] and shape["block"] == [32, 4, 1]
            assert target["measurements"][key] == dict(kernel_ns=phase["leader_ns"], grid_ns=shape["ns"],
                                                        decode_ns=phase["sum_ns"], batches=8, launches=320)
            for ns in (shape["ns"], phase["leader_ns"]):
                assert f'{ns / phase["sum_ns"]:.2%}' in doc


def test_dense_decode_rejections_follow_every_paired_timing():
    from itertools import product
    from statistics import median

    data = json.loads((RESULTS / "rtx-a6000-dense-20261222.json").read_bytes())
    doc = (ROOT / "docs/KERNEL_PROFILE.md").read_text()
    readme = (ROOT / "README.md").read_text().split("Two more decode kernels tested in isolation")[1].split("####")[0]
    assert data["g2"] is data["http_comparison"] is data["serving_authorized"] is data["matched_vllm"] is False
    assert data["isolated_pick"] is None and "vLLM" in readme and "G1" in readme
    assert data["inputs"] == "synthetic" and data["warmups"] == 8 and data["replays"] == 41
    assert data["statistic"] == "median_us" and "device_sha256" not in data["hardware"]
    widths = [2, 3, 4]
    assert data["checked_values_per_arm"] == sum(widths) * 3 * 8192
    orders = [("A", "B", "AA"), ("B", "A", "AA")]
    expected = list(product(range(3), widths, range(3), orders))
    assert data["processes"] == 2 * len(expected) * 3
    for name in ("warp-owner", "aligned-pair"):
        rows = data["comparisons"][name]
        assert [(r["block"], r["width"], r["seed"], tuple(r["order"])) for r in rows] == expected
        assert all(0 < r[k] < 1e9 for r in rows for k in ("A", "B", "AA"))
        gains = [1 - r["B"] / min(r["A"], r["AA"]) for r in rows]
        assert gains == [r["gain"] for r in rows]
        per_width = [median(r["gain"] for r in rows if r["width"] == w) for w in widths]
        wins, ties, losses = sum(g > 0 for g in gains), gains.count(0), sum(g < 0 for g in gains)
        assert wins < 54 and max(per_width) < .02
        assert data["summary"][name] == dict(wins=wins, ties=ties, losses=losses, eligible=False,
                                             median=median(gains), worst=min(gains), best=max(gains),
                                             by_width=per_width)
        percentages = " | ".join(f"{n:+.3%}" for n in [median(gains), *per_width])
        assert f"| {name} | {wins} | {ties} | {losses} | {percentages} |" in doc
        assert f"`{name}` beat both controls in **{wins}/54**" in readme or f"`{name}` in **{wins}/54**" in readme
