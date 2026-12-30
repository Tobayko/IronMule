"""Recompute the odd triple study tables and qualification."""

import hashlib
import json
import math
import re
from itertools import takewhile
from pathlib import Path
from statistics import median

from measurement_archive import study_history

ROOT = Path(__file__).resolve().parents[2]
RESULTS = "lab/portable_gpu/results/rtx-a6000-mixed-odd-20261221.json"
PRIOR = "lab/portable_gpu/results/rtx-a6000-mixed-fifo-20261220.json"
PRIOR_SHA256 = "c6681e5715f0f6823e68538751a455fa612418127e3abc57b87f308bc85bd378"
PRIOR_SOURCE = "11a9cf5df4054bf0404b8692358e5c926635b67cfb038aeb73cafdb368722ee4"
TAIL = "lab/portable_gpu/results/rtx-a6000-mixed-tail-20261221.json"
TAIL_SHA256 = "4046817da1bcc9d46a63eab826a663e57cd8b7d49f528dce9c05826847232b68"
TAIL_SOURCE = "aa8d630340b03e0c8b8b18adb27744f1376560cb12ef88a594a86270bfc9c01c"
INACTIVE_ODD = "inactive odd triple dispatch across both orders"
INACTIVE_PARTIAL = "inactive partial stream dispatch across both orders"
INACTIVE_EARLY = "inactive early stream dispatch across both orders"
COPY_WIDTHS = (2, 2, 4, 4, 8, 8, 16, 16, 8, 8, 4, 4, 2, 2)
RESULTS_SHA256 = "89dabb767ef936e2cc364534aad344f95d35a3800fe063cb0bfa82f2d2d4f45e"
TITLE = "Odd prompt triples on RTX A6000"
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


def _source_and_runtime(study):
    assert study["hardware"]["cc"] == "8.6" and study["hardware"]["vram_mib"] > 44000
    assert study["gguf_sha256"] == "3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375"
    assert re.fullmatch(r"[a-f0-9]{40}", study["measurement_source_tree"])
    assert re.fullmatch(r"[a-f0-9]{64}", study["source_summary_sha256"])
    runtime = study["runtime"]
    assert runtime["odd_dispatch"] == "odd-triple-v1"
    assert runtime["early_dispatch"] == "pre-reader-v1"
    assert runtime["tail_dispatch"] == "late-first-v1"
    assert runtime["partial_dispatch"] == "partial-stream-v1"
    assert runtime["arrival_policy"] == "fifo-enqueue-v2-drain-v1"
    assert runtime["group_equal_prompts"] is True
    assert type(runtime["prefill_pair_limit"]) is int and runtime["prefill_pair_limit"] == 2
    assert runtime["trial_proof"] == "committed-trial-v1"
    assert runtime["wave_policy"] == "paired-waves-v1"
    assert runtime["mmvq_oracle"] == "frozen-mmvq-v2"
    assert runtime["panel_feedback"] == "paired-panels-v1"
    assert runtime["ttft_feedback"] == "paired-width-v1"
    assert runtime["layout_feedback"] == "paired-layout-v1"
    assert runtime["training"] == "local-reduction-v1"
    assert runtime["continuation"] == "paired-continuation-v1"
    assert runtime["build_cache"] == "native-cmake-v1"
    for field in ("code_sha256", "generation_code", "bindings_sha256"):
        assert re.fullmatch(r"[a-f0-9]{64}", runtime[field])
    assert re.fullmatch(r"\d+\.\d+\.\d+", runtime["python"])
    assert all(type(runtime["stagger_feedback"][k]) is int for k in ("split", "mismatches"))

    raw = (ROOT / TAIL).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == TAIL_SHA256
    tail = json.loads(raw)
    assert tail["source_summary_sha256"] == TAIL_SOURCE != study["source_summary_sha256"]
    assert tail["schema"] == "ironmule.paired.study.v10"
    assert tail["runtime"]["tail_advice"] == runtime["tail_advice"]
    assert tail["gguf_sha256"] == study["gguf_sha256"]
    assert tail["hardware"]["gpu"] == study["hardware"]["gpu"]
    assert tail["audit_verified"] is tail["rollback_verified"] is True
    assert [r["qualified"] for r in tail["comparisons"]] == [True, False, False, False]
    attempted = tail["comparisons"][1:]
    assert all(r["matched"] is True and r["parent"] == "G1" for r in attempted)
    losses = [[_gains(order)["quality"]["ttft_p95_ms"] < 0 for order in row["timings"]]
              for row in attempted]
    assert sum(map(sum, losses)) == 4 and all(map(any, losses)) and all(map(any, zip(*losses, strict=True)))
    # The complete v14 study remains the source, including both independent G1 controls.
    raw = (ROOT / PRIOR).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PRIOR_SHA256
    prior = json.loads(raw)
    assert prior["source_summary_sha256"] == PRIOR_SOURCE != study["source_summary_sha256"]
    assert prior["schema"] == "ironmule.paired.study.v9"
    assert set(runtime) == set(prior["runtime"]) | {"tail_dispatch", "tail_advice", "early_dispatch", "odd_dispatch"}
    for key in ("stagger_prefix", "stagger_feedback", "load_advice", "load_dispatch", "stagger_dispatch",
                "partial_dispatch", "partial_advice"):
        assert runtime[key] == prior["runtime"][key]
    assert all(type(runtime["partial_advice"][k]) is int for k in ("split", "threshold", "mismatches"))
    assert prior["gguf_sha256"] == study["gguf_sha256"]
    assert prior["hardware"]["gpu"] == study["hardware"]["gpu"]
    assert prior["audit_verified"] is prior["rollback_verified"] is True
    assert prior["promotions"] == 1 and len(prior["comparisons"]) == 4
    assert [row["qualified"] for row in prior["comparisons"]] == [True, False, False, False]
    assert all(row["matched"] is True for row in prior["comparisons"])
    stage = prior["comparisons"][-1]
    assert stage["parent"] == "G1" and stage["partial_enabled"] is stage["partial_observed"] is True
    assert stage["strategy"]["burst"] == 1 and stage["strategy"]["stripe_map"][1]
    assert not any(stage["strategy"]["gather_map"]) and stage["generation_after"] == 1
    assert stage["answers_correct"] == 636 and stage["mixed_answers_correct"] == 108
    observed = []
    for index, timing in enumerate(stage["timings"]):
        assert timing["order"] == ORDERS[index]
        _width_two(timing, True)
        for arm in ARMS:
            _partial_counts(stage, timing, index, arm, prior=True)
        gains = _gains(timing)
        observed.append(gains)
        assert gains["aggregate"]["output_tps"] > stage["output_floor"]
        assert gains["quality"]["output_tps"] > 0 and gains["quality"]["ttft_p50_ms"] > 0
        assert gains["4"]["output_tps"] > 0
        assert all(min(gains[k].values()) >= 0 for k in ("2", "8", "16", "aggregate"))
    _load_diagnostics(stage, observed, True)
    assert stage["load_wins"] == ["2", "8", "16", "aggregate"]
    losses = {key: sum(row[key]["ttft_p95_ms"] < 0 for row in observed) for key in ("quality", "4")}
    assert losses == {"quality": 2, "4": 1}
    repeat, = stage["repeated_losses"]
    assert repeat["load"] == "quality" and repeat["metric"] == "ttft_p95_ms"
    assert repeat["loss_at_least"] == min(-row["quality"]["ttft_p95_ms"] for row in observed)
    advice = runtime["tail_advice"]
    assert advice == {"source": PRIOR_SOURCE, "split": runtime["stagger_prefix"],
                      "mixed_orders": losses["quality"], "four_orders": losses["4"]}
    assert all(type(advice[k]) is int for k in ("split", "mixed_orders", "four_orders"))


def _maps(stage):
    """Rebuild allowed maps from the slower repeats and faster G1 measurements."""
    plan = stage["strategy"]
    evidence, probes = stage["map_evidence"], stage["direct_probes"]
    assert type(probes) is int and 14 <= probes <= 30 and probes % 2 == 0
    assert type(evidence) is list and len(evidence) == 2
    selected, used = 0, set()
    for packed, row in enumerate(evidence):
        assert set(row) == {"packed", "faster_parent_decode_ms", "slower_uniform_decode_ms",
                            "combined", "measured_odd_triple", "slower_uniform_four_ms"}
        assert type(row["packed"]) is int and row["packed"] == packed
        baseline, sweeps = row["faster_parent_decode_ms"], row["slower_uniform_decode_ms"]
        assert baseline == evidence[0]["faster_parent_decode_ms"]
        assert type(sweeps) is dict and set(sweeps) <= {"8", "16", "32"}
        tails = row["slower_uniform_four_ms"]
        assert type(tails) is dict and set(tails) == set(sweeps)
        assert all(type(x) in (float, int) and 0 < x < 120000 for x in tails.values())
        for vector in [baseline, *sweeps.values()]:
            assert type(vector) is list and len(vector) == 3
            assert all(type(n) in (float, int) and 0 < n < 120000 for n in vector)
        combined = []
        for i, control in enumerate(baseline):
            time, stripe = min(((v[i], int(k)) for k, v in sweeps.items()), default=(control, 0))
            combined.append(stripe if time * 1.01 < control else 0)
        assert row["combined"] == combined and all(type(n) is int for n in row["combined"])
        standard = [[int(k)] * 3 for k in sweeps]
        if any(combined):
            standard.append(combined)
        observations = row["measured_odd_triple"]
        assert type(observations) is list and [o["burst"] for o in observations] in ([], [1], [1, 0])
        if plan["packed"] == packed:
            assert plan["stripe_map"] in standard
            assert any(r["selected"] for r in observations) is ("odd_triple" in plan)
        for record in observations:
            fields = {"probe_indexes", "reference_indexes", "burst", "matched", "reference_map",
                      "stripe_map", "selected", "eligible", "odd_triples", "observed_split_triples"}
            assert canonical(record["odd_triples"]) == canonical([[0, 1], [0, 1]])
            assert canonical(record["observed_split_triples"]) == canonical([1, 1])
            if record["matched"]:
                fields.update(("p95_four_ms", "reference_four_ms", "width_four_improved",
                               "decode_projection_guard", "mixed_improved"))
            assert set(record) == fields
            assert type(record["burst"]) is int
            assert type(record["matched"]) is type(record["selected"]) is type(record["eligible"]) is bool
            refs, samples = record["reference_indexes"], record["probe_indexes"]
            assert type(refs) is type(samples) is list and len(refs) == len(samples) == 2
            assert all(type(n) is int for n in refs + samples)
            assert 0 < refs[0] < refs[1] < samples[0] < samples[1] < probes
            assert samples[0] >= 14 and samples[1] == samples[0] + 1 and 13 not in refs
            assert not used.intersection(samples)
            used.update(samples)
            anchor, mapping = record["reference_map"], record["stripe_map"]
            for vector in (anchor, mapping):
                assert type(vector) is list and len(vector) == 3
                assert all(type(v) is int and v in (0, 8, 16, 32) for v in vector)
            assert mapping == anchor and mapping in standard
            if record["burst"]:
                if len(set(anchor)) == 1:
                    start = 2 * (8, 16, 32).index(anchor[0]) + 1 + packed
                    assert refs == [start, 13 - start]
                else:
                    assert refs[0] >= 14 and refs[0] + 1 == refs[1]
            else:
                assert refs == observations[0]["probe_indexes"] and observations[0]["eligible"] is True
                assert anchor == mapping == observations[0]["stripe_map"]
            if record["matched"]:
                for vec in ("p95_four_ms", "reference_four_ms"):
                    assert type(record[vec]) is list and len(record[vec]) == 2
                    assert all(type(x) in (float, int) and 0 < x < 120000 for x in record[vec])
                if record["burst"] and len(set(anchor)) == 1:
                    assert max(record["reference_four_ms"]) == tails[str(anchor[1])]
                if not record["burst"]:
                    assert record["reference_four_ms"] == observations[0]["p95_four_ms"]
                faster = max(record["p95_four_ms"]) < max(record["reference_four_ms"])
                assert record["width_four_improved"] is faster
                assert type(record["mixed_improved"]) is type(record["decode_projection_guard"]) is bool
                allowed = record["mixed_improved"] and record["decode_projection_guard"]
                # This v17 probe leaves all regular columns unchanged.
                # Four-way tail observations still feed the ranking term.
                assert record["eligible"] is allowed
            else:
                assert record["eligible"] is False
            chosen = ("odd_triple" in plan and plan["packed"] == packed
                      and plan["burst"] == record["burst"] and plan["stripe_map"] == mapping)
            assert record["selected"] is chosen
            if chosen:
                assert record["eligible"] and "bins" not in plan
                selected += 1
    assert selected == int("odd_triple" in plan)


def _stagger(stage):
    plan = stage["strategy"]
    bins = "bins" in plan
    odd = "odd_triple" in plan
    if odd:
        assert not bins and type(plan["odd_triple"]) is int and plan["odd_triple"] == 1
    assert canonical(stage["nominated_odd_triples"]) == canonical([[0, 1]] * 3 if odd else [])
    assert not {"cohort", "lead", "short", "join", "partial", "tail", "early"}.intersection(plan)
    assert type(plan["triple"]) is int and plan["triple"] == 0
    receipt = stage["direct_stagger"]
    assert set(receipt) == {"controls", "nominated", "confirmation", "deferrals"}
    assert len(receipt["controls"]) == len(receipt["nominated"]) == 2
    assert receipt["deferrals"] == []
    reference = receipt["controls"][0]["digest"]
    assert re.fullmatch(r"[a-f0-9]{64}", reference)
    for i, row in enumerate([*receipt["controls"], *receipt["nominated"], receipt["confirmation"]]):
        fields = {"split", "first_ms", "elapsed", "digest", "short_calls", "pairs"}
        if i >= 2 and bins:
            fields.add("moves")
            assert type(row["moves"]) is int and row["moves"] == 1
        if i >= 2 and odd:
            fields.add("odd_triples")
            assert type(row["odd_triples"]) is int and row["odd_triples"] == 1
        assert set(row) == fields and row["digest"] == reference
        assert type(row["split"]) is int and row["split"] == 7
        expected = 5 - int(i >= 2 and odd)
        assert type(row["pairs"]) is int and row["pairs"] == expected
        batches = 16 - expected - 3*int(odd) if i >= 2 else 0
        assert type(row["short_calls"]) is int and 39 * batches <= row["short_calls"] <= 40 * batches
        ttft, elapsed = row["first_ms"], row["elapsed"]
        assert type(elapsed) in (int, float) and 0 < elapsed < 120000
        assert type(ttft) is list and len(ttft) == 16 and ttft == sorted(ttft)
        assert all(type(value) in (int, float) and 0 < value <= elapsed for value in ttft)


def _partial_counts(stage, order, index, arm, *, prior=False):
    panels = order["arrivals"][arm]
    quality = panels["quality"]
    enabled = arm == "B" and stage["partial_enabled"]
    assert quality["partial_enabled"] is enabled
    waves = quality["partial_events_by_wave"]
    assert type(waves) is list and len(waves) == 2 and type(waves[0]) is list and waves[1] == []
    events = waves[0]
    assert enabled or not events
    if arm == "B":
        assert json.dumps(waves, sort_keys=True) == json.dumps(stage["partial_by_order_and_wave"][index],
                                                             sort_keys=True)
    for key in ("partial_held", "partial_count"):
        assert type(quality[key]) is int and quality[key] >= 0
        assert all(type(panels[k][key]) is int and panels[k][key] == 0
                   for k in ("2", "4", "8", "16", "aggregate"))
    for load in LOADS:
        assert not any(key.startswith("join_") for key in panels[load])
    narrow, = panels["width_two"]["quality"]
    groups = quality["groups"] - len(narrow["groups"])
    streamed = quality["streamed"] - sum(row["streamed"] for row in narrow["groups"])
    assert 1 <= groups <= 16 and 0 <= streamed <= 16 - groups
    assert quality["partial_count"] == len(events) <= min(groups, 2, quality["drain_checks"])
    covered = delivered = held = first = 0
    for event in events:
        counts = {"depth", "capacity", "limit_ms", "waited_us", "joined", "drained", "streamed",
                  "first_us", "scan_us", "drain_us"}
        assert set(event) == counts | {"dispatch", "drain_gaps_us", "partial"} | (set() if prior else {"early"})
        assert all(type(event[k]) is int and 0 <= event[k] < 2**53 for k in counts)
        depth, streams = event["depth"], event["streamed"]
        assert event["capacity"] == 16 and 1 <= depth <= 3 and depth + streams <= 16
        assert event["limit_ms"] == event["waited_us"] == event["joined"] == event["drained"] == 0
        assert event["drain_gaps_us"] == []
        dispatch = event["dispatch"]
        assert set(dispatch) == {"batch_us", "sent_us", "ready_us", "frame_us", "consumers", "second_us"}
        assert all(type(value) is int and 0 <= value < 2**53 for value in dispatch.values())
        assert dispatch["consumers"] == depth
        assert dispatch["batch_us"] <= event["scan_us"] <= event["drain_us"] <= dispatch["sent_us"]
        assert dispatch["sent_us"] <= dispatch["ready_us"] <= dispatch["frame_us"] <= dispatch["second_us"]
        assert dispatch["second_us"] > 0
        marker = event["partial"]
        assert set(marker) == {"width", "gaps_us", "matched", "max_tokens"}
        assert all(type(marker[k]) is int for k in ("width", "matched", "max_tokens"))
        assert marker["max_tokens"] == 32 and 6 <= marker["width"] < 16
        gaps = marker["gaps_us"]
        assert type(gaps) is list and len(gaps) == marker["width"] - depth == marker["matched"] <= streams
        assert all(type(gap) is int and 0 <= gap <= event["scan_us"] for gap in gaps)
        assert sorted(gaps) == gaps and gaps[0] == event["first_us"]
        covered += depth + streams
        held += len(gaps)
        delivered += streams
        first += depth
    assert held == quality["partial_held"] and delivered <= streamed
    assert first <= quality["initial"] - 1
    assert 0 <= groups - len(events) <= 16 - covered
    if groups == len(events):
        assert covered == 16 and delivered == streamed


def _early_event(event, mixed):
    counts = {"depth", "capacity", "limit_ms", "waited_us", "joined", "drained", "streamed",
              "first_us", "scan_us", "drain_us"}
    assert type(event) is dict and set(event) == counts | {"dispatch", "drain_gaps_us", "partial", "early"}
    assert all(type(event[k]) is int and 0 <= event[k] < 2**53 for k in counts)
    initial = event["depth"] + event["drained"]
    assert event["capacity"] == 16 and event["depth"] >= 1 and initial + event["streamed"] <= 16
    assert event["limit_ms"] == event["waited_us"] == event["joined"] == 0
    direct = event["drain_gaps_us"]
    assert type(direct) is list and len(direct) == event["drained"] and direct == sorted(direct)
    assert all(type(g) is int and 0 <= g <= event["scan_us"] for g in direct)
    dispatch = event["dispatch"]
    assert set(dispatch) == {"batch_us", "sent_us", "ready_us", "frame_us", "consumers", "second_us"}
    assert all(type(v) is int and 0 <= v < 2**53 for v in dispatch.values())
    assert dispatch["consumers"] == initial
    assert dispatch["batch_us"] <= event["scan_us"] <= event["drain_us"] <= dispatch["sent_us"]
    assert dispatch["sent_us"] <= dispatch["ready_us"] <= dispatch["frame_us"] <= dispatch["second_us"]
    assert dispatch["second_us"] > 0
    early = event["early"]
    assert type(early) is dict and set(early) == {"at_us", "sent", "matched", "gaps_us", "max_tokens"}
    assert all(type(early[k]) is int for k in ("at_us", "sent", "matched", "max_tokens"))
    assert dispatch["sent_us"] <= early["at_us"] <= dispatch["ready_us"]
    gaps = early["gaps_us"]
    assert type(gaps) is list and 0 < early["sent"] == early["matched"] == len(gaps) <= event["streamed"]
    assert all(type(g) is int and 0 <= g <= early["at_us"] for g in gaps) and gaps == sorted(gaps)
    assert (direct or gaps)[0] == event["first_us"]
    if mixed:
        prefix = event["partial"]["gaps_us"]
        assert early["max_tokens"] == 32 and gaps[:len(prefix)] == prefix
        assert all(g >= event["drain_us"] for g in gaps[len(prefix):])
    else:
        assert event["partial"] is None and early["max_tokens"] == 128 and initial % 2 == 1
        assert gaps[0] >= event["drain_us"] and (not direct or direct[-1] <= gaps[0])


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _early_counts(stage, order, index, arm):
    panels = order["arrivals"][arm]
    enabled = arm == "B" and stage["early_enabled"]
    copy = panels["aggregate"]["early_events_by_wave"]
    quality = panels["quality"]["early_events_by_wave"]
    assert canonical(quality) == canonical(panels["quality"]["partial_events_by_wave"])
    if arm == "B":
        assert canonical(copy + quality) == canonical(stage["early_by_order_and_wave"][index])
    for key in LOADS:
        panel = panels[key]
        waves = panel["early_events_by_wave"]
        schedule = (16, 2) if key == "quality" else COPY_WIDTHS
        if key.isdigit():
            schedule = tuple(w for w in COPY_WIDTHS if w == int(key))
            subset = [row for row, w in zip(copy, COPY_WIDTHS, strict=True) if w == int(key)]
            assert canonical(waves) == canonical(subset)
        assert panel["early_enabled"] is enabled
        assert all(type(panel[k]) is int and panel[k] >= 0 for k in (
            "waves", "requests", "early_count", "early_sent", "groups", "drain_checks",
            "drained", "initial", "joined", "streamed",
        ))
        assert sum(panel[k] for k in ("initial", "joined", "drained", "streamed")) == panel["requests"]
        assert type(waves) is list and len(waves) == len(schedule) == panel["waves"]
        assert sum(schedule) == panel["requests"]
        for pos, (events, width) in enumerate(zip(waves, schedule, strict=True)):
            assert type(events) is list and (enabled or not events)
            for event in events:
                _early_event(event, key == "quality")
            assert sum(e["dispatch"]["consumers"] + e["streamed"] for e in events) <= width
            if key == "2" and events:
                event, = events
                trace = event["dispatch"]
                assert panels["width_two"]["copy"][pos]["groups"] == [{
                    "initial": 1, "streamed": 1, "first_us": trace["frame_us"], "second_us": trace["second_us"],
                }]
        fired = [e for events in waves for e in events]
        assert type(panel["early_count"]) is type(panel["early_sent"]) is int
        assert panel["early_count"] == len(fired) <= panel["drain_checks"] <= panel["groups"]
        streams = sum(e["streamed"] for e in fired)
        assert panel["early_sent"] == sum(e["early"]["sent"] for e in fired) <= streams <= panel["streamed"]
        assert sum(e["depth"] for e in fired) <= panel["initial"]
        assert sum(e["drained"] for e in fired) <= panel["drained"]


def _counts(stage, order, index, evolved, lead):
    assert set(order["arrivals"]) == set(ARMS)
    for arm in ARMS:
        quality = order["arrivals"][arm]["quality"]
        assert (quality["waves"], quality["requests"]) == (2, 18)
        _partial_counts(stage, order, index, arm)
        _early_counts(stage, order, index, arm)
        assigned = arm == "B" and stage["odd_triple_enabled"]
        assert quality["odd_triple_enabled"] is assigned
        wide, pairs = quality["odd_triples_by_wave"], quality["prefill_pairs_by_wave"]
        assert type(wide) is type(pairs) is list and len(wide) == len(pairs) == 2
        assert all(type(n) is int and n >= 0 for n in wide + pairs)
        assert wide[0] <= int(assigned) and wide[1] == pairs[1] == 0
        assert wide[0] + pairs[0] <= 6 and sum(wide) == quality["short_triples"]
        assert sum(pairs) == quality["prefill_pairs"]
        assert 2*sum(pairs) + 3*sum(wide) == quality["grouped"]
        for load in LOADS:
            panel = order["arrivals"][arm][load]
            assert panel["long_triples"] == panel["short_quads"] == 0
            assert load == "quality" or panel["short_triples"] == 0
        if arm == "B":
            assert stage["odd_triples_by_order"][index] == sum(wide)
            for n, width, p, t in zip(quality["short_mmq_calls_by_wave"], (16, 2), pairs, wide, strict=True):
                batches = width - p - 3*t
                assert not n or evolved and 39*batches <= n <= 40*batches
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
    assert stage["quality_by_category"] == {"arithmetic": 36, "extraction": 36, "facts": 36}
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
        _maps(stage)
        for key in ("packed", "burst"):
            assert type(stage["strategy"][key]) is int and stage["strategy"][key] in (0, 1)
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
        assert stage["strategy"] == {} and "direct_stagger" not in stage and "map_evidence" not in stage
    if evolved:
        plan = stage["strategy"]
        waits = plan["gather_map"]
        assert type(waits) is list and len(waits) == 8
        assert all(type(v) is int and v in (0, 2, 4) for v in waits)
        assert plan["gather"] == max(waits)
        assert waits == stage["applied_waits"] == stage["learned_waits"] == stage["fifo"]["gather_map"]
    odd = "odd_triple" in stage["strategy"]
    assert stage["odd_triple_enabled"] is odd
    observed_odd = stage["odd_triples_by_order"]
    assert type(observed_odd) is list and len(observed_odd) == 2
    assert all(type(n) is int and 0 <= n <= int(odd) for n in observed_odd)
    partial = evolved and stage["strategy"]["burst"] == 1 and not any(stage["strategy"]["gather_map"])
    assert stage["partial_enabled"] is partial
    held = stage["partial_by_order_and_wave"]
    assert type(held) is list and len(held) == 2
    active = any(events for order in held for events in order)
    assert stage["partial_observed"] is active
    assert partial or not active
    assert stage["early_enabled"] is partial
    sent = stage["early_by_order_and_wave"]
    assert type(sent) is list and len(sent) == 2 and all(type(o) is list and len(o) == 16 for o in sent)
    early = any(events for order in sent for events in order)
    assert stage["early_observed"] is early
    assert (partial or not early) and (not active or early)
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
    if partial and not active:
        reasons.append(INACTIVE_PARTIAL)
        mixed_path = False
    if partial and not early:
        reasons.append(INACTIVE_EARLY)
        mixed_path = False
    if odd and not any(observed_odd):
        reasons.append(INACTIVE_ODD)
        mixed_path = False
    assert stage["matched"] is (not any(mismatches))
    _load_diagnostics(stage, observed, mixed_path)
    assert stage["mixed_capacity_passed"] is capacity_passed
    if evolved:
        assert stage["mixed_capacity_log_gains"] == (capacity if stage["matched"] else None)
    assert stage["reasons"] == reasons
    assert stage["qualified"] is (not reasons)
    cells = [" / ".join(f"{change:+.2%}" for change in pair) for pair in zip(*panels, strict=True)]
    return cells, spread


def test_mixed_odd_numbers_and_vetoes():
    raw = (ROOT / RESULTS).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == RESULTS_SHA256
    study = json.loads(raw)
    assert study["schema"] == "ironmule.paired.study.v12"
    assert study["model"] == "Qwen3.5-35B-A3B-Q4_K_M"
    assert study["hardware"]["gpu"] == "NVIDIA RTX A6000"
    _source_and_runtime(study)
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
