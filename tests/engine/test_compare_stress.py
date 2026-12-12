"""Mutation tests for the paired HTTP verdict. All data is synthetic, including the SSE clock."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ironmule.factual_gate import cases
from ironmule_product import compare


@pytest.fixture
def report():
    """Three complete, winning rounds. Mutate a single cell without weakening the controls."""
    artifacts = {"gguf_sha256": "a" * 64, "tokenizer_sha256": "b" * 64}
    protocol = dict(id=compare.PROTOCOL, engines=list(compare.ENGINES), concurrency=[1, 64], requests=8,
                    max_tokens=17, repeats=3, seed=7301, vllm_mode="default", ttft_definition=compare.TTFT_DEFINITION,
                    gap_definition=compare.GAP_DEFINITION, tpot_definition=compare.TPOT_DEFINITION)
    data = dict(protocol=protocol, runs=[], arms=[], device="cpu:fixture", artifacts=artifacts, status="complete",
                stage="finished", schema="ironmule.compare.v1")
    for engine in protocol["engines"]:
        speed = 1 if engine == "ironmule" else 2
        for rep in range(3):
            identity = dict(**artifacts, version="fixture", device=data["device"], placement_verified=True,
                            autonomous=engine == "ironmule", baseline_stock=engine == "llama_cpp")
            data["arms"].append(dict(engine=engine, repeat=rep, identity=identity,
                                     tokenization=dict(verified=True, digest=f"{rep + 1:064x}")))
            for width in protocol["concurrency"]:
                answers = {q.key: True for q in cases(7301 + 1009 * rep + width)}
                quality = dict(passed=18, total=18, answers=answers, prompt_tokens=[12] * 18)
                sample = dict(tokens=17, prompt_tokens=42, finish_reason="length", visible_ttft_ms=10 * speed,
                              visible_span_ms=16 * speed, first_gap_ms=speed, max_gap_ms=speed)
                metrics = compare.performance_metrics([sample] * max(8, width), speed, visible_only=True)
                data["runs"].append(dict(engine=engine, repeat=rep, concurrency=width, quality=quality, **metrics))
    assert compare.evaluate(data)["faster_on_all_metrics"]
    return data


@pytest.mark.parametrize("event", ["first", "last", "coalesced"])
def test_visible_stalls_at_the_64_client_p95_boundary(report, monkeypatch, event):
    """Feed timestamped SSE frames through the production parser. No client sleeps or timing tolerances."""
    def read(worst):
        clock = 0.
        frames = []
        for i in range(17):
            delay = 6 if worst and (event, i) in {("first", 1), ("last", 16)} else 1
            coalesced = worst and event == "coalesced"
            if coalesced and i:
                continue
            text = "a" * (17 if coalesced else 1)
            frames.append((delay, {"choices": [{"delta": {"content": text}}]}))
        frames.append((1, {"choices": [{"finish_reason": "length"}],
                           "usage": {"prompt_tokens": 42, "completion_tokens": 17}}))

        def readline(limit):
            nonlocal clock
            if not frames:
                return b"data: [DONE]"
            delay, frame = frames.pop(0)
            clock += delay / 1024
            return b"data: " + json.dumps(frame).encode()

        connection = SimpleNamespace(connect=lambda: None, close=lambda: None, request=lambda *args: None,
                                     sock=SimpleNamespace(settimeout=lambda _: None),
                                     getresponse=lambda: SimpleNamespace(status=200, readline=readline))
        monkeypatch.setattr(compare, "time", SimpleNamespace(perf_counter=lambda: clock, monotonic=lambda: clock))
        monkeypatch.setattr(compare.http.client, "HTTPConnection", lambda *_a, **_kw: connection)
        return compare.stream("ironmule", {"base_url": "http://localhost", "model_id": "fixture"}, "abc", 17, 1.)

    normal, stalled = read(False), read(True)
    cell = report["runs"][3]  # IronMule, second round, 64 clients
    if event != "coalesced":
        cell.update(compare.performance_metrics([normal] * 61 + [stalled] * 3, 1, visible_only=True))
        assert compare.evaluate(report)["faster_on_all_metrics"]
    count = 1 if event == "coalesced" else 4
    cell.update(compare.performance_metrics([normal] * (64 - count) + [stalled] * count, 1, visible_only=True))
    verdict = compare.evaluate(report)
    assert verdict["status"] == "qualifies" and not verdict["faster_on_all_metrics"]
    loads = verdict["by_opponent"]["vllm"]["by_concurrency"]
    assert loads["1"]["faster_on_all_metrics"]
    assert set(loads["64"]["strict_reasons"]) == {
        "coalesced": {"gaps_unverified", "tpot_unverified"},
        "first": {"p95_first_gap_not_lower", "p95_max_gap_not_lower"},
        "last": {"p95_max_gap_not_lower"},
    }[event]


@pytest.mark.parametrize("field,value", [
    ("device", "cpu:other"), ("gguf_sha256", "d" * 64), ("tokenizer_sha256", "e" * 64), ("version", None),
])
def test_consistently_foreign_reference_cannot_win_a_pair(report, field, value):
    # A stable but different machine or artifact can pass checks within each engine separately.
    for arm in report["arms"]:
        if arm["engine"] == "vllm":
            arm["identity"][field] = value
    verdict = compare.evaluate(report)
    assert verdict["status"] == "incomplete" and not verdict["faster_on_all_metrics"]
    assert verdict["by_opponent"]["vllm"]["status"] == "incomplete"
    assert verdict["by_opponent"]["llama_cpp"]["faster_on_all_metrics"]


@pytest.mark.parametrize("mutation", ["rounded_rate", "impossible_ttft", "duplicate_arm", "truncated_digest",
                                      "inactive_agent", "missing_seed", "missing_requests", "old_holdout", "timeout",
                                      "missing_id", "missing_vllm_mode", "boolean_repeat", "invalid_ggml"])
def test_corrupt_evidence_never_qualifies(report, mutation):
    row = report["runs"][3]
    if mutation == "rounded_rate":
        # Rounding one stored rate up can cross 3% even when it is close to the recomputed rate.
        row["wall_s"] = 2 / (1.03 - 1e-10)
        row["requests_per_second"] = row["requests"] / row["wall_s"]
        row["tokens_per_second"] = row["completion_tokens"] * 1.03 / 2
    elif mutation == "impossible_ttft":
        report["runs"][-1]["ttft_p95_ms"] = 2001
    elif mutation == "duplicate_arm":
        report["arms"].append(report["arms"][0].copy())
    elif mutation == "truncated_digest":
        for arm in report["arms"]:
            arm["tokenization"]["digest"] = "0"
    elif mutation == "inactive_agent":
        report["arms"][0]["identity"]["autonomous"] = False
    elif mutation == "boolean_repeat":
        row["repeat"] = True  # True can alias the dictionary key for repetition 1.
    elif mutation == "invalid_ggml":
        report["arms"][0]["identity"]["ggml"] = "broken"
    elif mutation.startswith("missing_"):
        report["protocol"].pop(mutation.removeprefix("missing_"))
    elif mutation == "old_holdout":
        row["quality"] = report["runs"][1]["quality"]
    elif mutation == "timeout":
        report["status"] = "timeout"
    verdict = compare.evaluate(report)
    assert verdict["status"] == "incomplete" and not verdict["faster_on_all_metrics"]


@pytest.mark.parametrize("mutation", ["overlapping_gaps", "boolean_sample"])
def test_inconsistent_stream_evidence_only_blocks_the_strict_flag(report, mutation):
    row = report["runs"][3]
    if mutation == "overlapping_gaps":
        # Two distinct pauses cannot add up to more than the entire visible interval.
        row["first_gap_ms"][0], row["max_gap_ms"][0] = 8, 9
    else:
        row["tpot_ms"][0] = True  # Compares equal to 1.0 in Python.
    verdict = compare.evaluate(report)
    assert verdict["status"] == "qualifies" and not verdict["faster_on_all_metrics"]


def test_stress_workload_has_paired_prefixes_and_independently_solvable_answers():
    from collections import Counter
    import re

    from ironmule.factual_gate import correct

    for seed in range(25):
        args = SimpleNamespace(stress=True, seed=seed, concurrency=[8], requests=8)
        prompts, questions = compare.workloads(args, 0)[8]
        assert compare.workloads(args, 0)[8] == (prompts, questions)
        assert len(set(prompts)) == 8
        assert len(prompts[1]) < 100 and len(prompts[0]) > 1200
        assert prompts[0].split(" Compare ")[0] == prompts[2].split(" Compare ")[0]
        assert len({q.key for q in questions}) == len({q.prompt for q in questions}) == 36
        assert questions[:18] == cases(seed + 8)
        extra = questions[18:]
        assert Counter(q.category for q in extra) == {"inventory": 6, "routing": 6, "revisions": 6}
        for q in extra:
            if q.category == "inventory":
                start, boxes, size, shipped = map(int, re.findall(r"\d+", q.prompt))
                expected = str(start - shipped + size * boxes)
            else:
                records, query = q.prompt.split(" What is ")
                key, = re.findall(r"\d+", query)
                if q.category == "routing":
                    bins = dict(re.findall(r"Parcel (\d+) goes to bin (\d+)", records))
                    codes = dict(re.findall(r"Bin (\d+) has code (\d+)", records))
                    expected = codes[bins[key]]
                else:
                    values = re.findall(rf"Ticket {key} approved (\d+)", records)
                    assert len(values) == 2 and not correct(q, values[0])
                    draft, = re.findall(rf"Ticket {key} draft (\d+)", records)
                    assert not correct(q, draft)
                    expected = values[-1]
            assert correct(q, expected) and not correct(q, expected + " or 0")
        for a, b in zip(extra[6::2], extra[7::2], strict=True):
            assert a.prompt.split(" What is ")[0] == b.prompt.split(" What is ")[0]
            assert not correct(a, b.expected) and not correct(b, a.expected)


def test_stress_cannot_borrow_a_standard_pass_or_hide_a_lost_answer(report):
    report["protocol"]["id"] = compare.compare_stress.PROTOCOL
    assert compare.evaluate(report)["status"] == "incomplete"
    for row in report["runs"]:
        seed = 7301 + 1009 * row["repeat"] + row["concurrency"]
        answers = {q.key: True for q in compare._holdout(seed, True)}
        row["quality"] = dict(answers=answers, passed=36, total=36, prompt_tokens=[12] * 36)
    assert compare.evaluate(report)["faster_on_all_metrics"]
    lost = report["runs"][0]["quality"]
    lost["answers"]["7302:routing-5"] = False
    lost["passed"] -= 1
    assert "quality_regressed" in compare.evaluate(report)["reasons"]
    for row in report["runs"]:
        if row["engine"] == "vllm":
            for key in row["quality"]["answers"]:
                if ":revisions-" in key:
                    row["quality"]["answers"][key] = False
                    row["quality"]["passed"] -= 1
    assert "uninformative_quality_reference" in compare.evaluate(report)["reasons"]
