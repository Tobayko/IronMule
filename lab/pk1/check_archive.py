"""Offline checks for PK1. Run python -m pytest -n0 lab/pk1/check_archive.py from the checkout."""
import json
import math
import re
from fractions import Fraction
from statistics import median

import pytest

from ironmule.factual_gate import cases
from lab.pk1.score_archive import ARCHIVE, PODS, WIDTHS, compare, summary

DATED = sorted(ARCHIVE.glob("a100-ironmule-http-2*-*.jsonl"))
LEGACY = [ARCHIVE / f"a100-ironmule-http-pod{i}-{tag}.jsonl"
          for i, tag in [(17, "pk5"), (19, "sv1"), (20, "sv3"), (21, "sv4")]]


def read(path):
    def unique(pairs):
        assert len(dict(pairs)) == len(pairs), f"duplicate JSON key in {path.name}"
        return dict(pairs)

    return [json.loads(line, object_pairs_hook=unique) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("path", DATED)
def test_public_fields(path):
    """Catch accidental raw logs or text. Human review of experiment labels is still necessary."""
    fields = {"label", "engine", "repeat", "width", "seed", "prompt_sha256", "tok_s", "wall_s",
              "ttft_p50_ms", "ttft_p95_ms", "tokens", "prompt_tokens", "generation", "prompt_lengths",
              "texts", "missed", "quality"}
    intervals = {"queue_ms", "dispatch_to_first_ms", "first_to_end_ms"}
    for row in read(path):
        assert fields <= row.keys() <= fields | intervals | {"live_error"}
        assert re.fullmatch(r"[a-zA-Z0-9._-]{1,48}", row["label"])
        assert re.fullmatch(r"[0-9a-f]{16}", row["texts"])
        if "live_error" in row:
            assert re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", row["live_error"])
        for key in intervals & row.keys():
            assert len(row[key]) == 2 and all(type(x) in (int, float) and math.isfinite(x) for x in row[key])
            assert 0 <= row[key][0] <= row[key][1]


@pytest.mark.parametrize("path", LEGACY + DATED)
def test_against_independent_median_calculation(path):
    def mid(rows, width, key):
        return median(Fraction(str(r[key])) for r in rows if r["width"] == width)

    report = compare(path)
    rows = read(path)
    references = {pod: read(ARCHIVE / f"a100-vllm-awq-pod{pod}.jsonl") for pod in PODS}
    assert report["ironmule_evidence"] == ("legacy_aggregates" if path in LEGACY else "per_request")
    assert report["vllm_evidence"] == "legacy_aggregates"
    assert "Cross-pod" in summary(report)
    for width in WIDTHS:
        rate, p95 = mid(rows, width, "tok_s"), mid(rows, width, "ttft_p95_ms")
        quality = all(r["quality"] == "18/18" for r in rows if r["width"] == width)
        for pod, archive in references.items():
            goal, limit = mid(archive, width, "tok_s") * 11 / 10, mid(archive, width, "ttft_p95_ms")
            check = report["clients"][width]["plus_10_percent_by_pod"][pod]
            assert check["target_tok_s"] == float(goal)
            assert check["wave_gap_ms"] == pytest.approx(1000 * 32 * max(width, 8) * (1 / rate - 1 / goal))
            assert check["ttft_p95_gap_ms"] == float(p95 - limit)
            assert check["meets_all"] == (rate >= goal and p95 <= limit and quality)


@pytest.fixture
def synthetic(tmp_path):
    """A synthetic win against all four records. Keep it outside the archive."""
    rows = read(ARCHIVE / "a100-ironmule-http-20261211-steady.jsonl")
    for row in rows:
        rate, p95 = {1: (60, 177.6), 8: (218, 767.8), 32: (323, 2785.3)}[row["width"]]
        row.update(label="synthetic", tok_s=rate, wall_s=round(row["tokens"] / rate, 3),
                   ttft_p50_ms=p95 / 2, ttft_p95_ms=p95)

    def evaluate():
        path = tmp_path / "candidate.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return compare(path)

    return rows, evaluate


def test_readme_rates_and_gains_come_from_one_qualified_run():
    readme = (ARCHIVE.parents[2] / "README.md").read_text()
    section = readme.split("### Qwen3-32B on one A100 against vLLM", 1)[1].split("<details>", 1)[0]
    source = re.search(r"python -m lab.pk1.score_archive lab/pk1/results/([\w.-]+\.jsonl) --summary", section)
    assert source and f"](lab/pk1/results/{source[1]})" in section
    result = compare(ARCHIVE / source[1])
    assert result["plus_10_percent"]["all_loads_by_pod"][21]["meets_all"]
    if "all four runs" in section:
        assert result["plus_10_percent"]["all_loads_and_pods"]["meets_all"]
        assert len(result["plus_10_percent"]["all_loads_by_pod"]) == 4
    if "two of four" in section:
        matched = result["plus_10_percent"]["all_loads_by_pod"]
        assert {pod for pod, values in matched.items() if values["meets_all"]} == {20, 21}
    holdout = ARCHIVE / f"a100-holdout-20261212-{result['label']}.json"
    assert f"](lab/pk1/results/{holdout.name})" in section
    checks = json.loads(holdout.read_text())["waves"]
    assert sum(len(row["cases"]) for row in checks) == 180 and not any(row["missed"] for row in checks)
    for width, load in result["clients"].items():
        rate = load["ironmule_median"]["tok_s"]
        refs = load["vllm_medians_by_pod"]
        last, best = refs[21]["tok_s"], max(row["tok_s"] for row in refs.values())
        assert best == refs[19]["tok_s"]
        expected = (f"| {width} | {rate:.2f} | {last:.2f} | {100 * (rate / last - 1):+.2f}% | "
                    f"{best:.2f} | {100 * (rate / best - 1):+.2f}% |")
        assert expected in section.splitlines()


@pytest.mark.parametrize("rate", [201.59, 201.596999, 201.597, 201.597001, 201.60])
def test_rate_boundary(synthetic, rate):
    rows, evaluate = synthetic
    for row in rows[1::3]:
        row.update(tok_s=rate, wall_s=round(256 / rate, 3))
    report = evaluate()
    check = report["clients"][8]["plus_10_percent_by_pod"][21]
    assert check["throughput_met"] == (rate >= 201.597) == (check["wave_gap_ms"] <= 0)
    assert report["plus_10_percent"]["all_loads_by_pod"][21]["meets_all"] == check["throughput_met"]
    if rate == 201.596999:
        assert report["clients"][8]["ratio_of_medians_vs_pod21"]["tok_s"] == 1.1
        assert "<+10.00%" in summary(report)


def test_all_loads(synthetic):
    _, evaluate = synthetic
    assert all(evaluate()["plus_10_percent"]["all_loads_and_pods"].values())


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("key", ["throughput_met", "ttft_p95_no_worse", "matches_quality"])
def test_failed_metric(synthetic, width, key):
    rows, evaluate = synthetic
    for row in rows:
        if row["width"] != width:
            continue
        if key == "throughput_met":
            row["tok_s"] -= 1
            row["wall_s"] = round(row["tokens"] / row["tok_s"], 3)
        elif key == "ttft_p95_no_worse":
            row["ttft_p95_ms"] += .1
        else:
            row.update(quality="17/18", missed=[cases(row["seed"])[0].key])
            break
    outcome = evaluate()["plus_10_percent"]["all_loads_and_pods"]
    assert {name for name, passed in outcome.items() if not passed} == {key, "meets_all"}


@pytest.mark.parametrize("index", range(9))
@pytest.mark.parametrize("change", ["seed", "missing", "score", "rate", "nan", "width", "lengths", "generation",
                                   "reorder", "drop", "duplicate", "latency", "digest", "label", "wall"])
def test_invalid_record(synthetic, index, change):
    rows, evaluate = synthetic
    row = rows[index]
    match change:
        case "seed": row["seed"] += 1
        case "missing": del row["generation"]
        case "score": row["quality"] = "17/18"
        case "rate": row["tok_s"] = -1
        case "nan": row["ttft_p95_ms"] = math.nan
        case "width": row["width"] = True
        case "lengths": row["prompt_lengths"][:2] = [34, 443]
        case "generation": row["generation"][:2] = [[31, "length"], [33, "length"]]
        case "reorder": rows[index], rows[index - 1] = rows[index - 1], row
        case "drop": rows.pop(index)
        case "duplicate": rows.insert(index, row)
        case "latency": row["ttft_p95_ms"] = 1e6
        case "digest": row["prompt_sha256"] = "0" * 64
        case "label": row["label"] = "other"
        case "wall": row["wall_s"] += .005
    with pytest.raises(ValueError):
        evaluate()


def test_december_profiles_are_bound_to_matching_qualified_gpu_results():
    """Cross-check published HTTP rows with the separate gate and native invocation records."""
    from ironmule.prefill_trial import verify

    stamp = "20261212"
    settings = json.loads((ARCHIVE / f"a100-settings-{stamp}.json").read_text())
    stress = json.loads((ARCHIVE / f"a100-followup-{stamp}.json").read_text())
    prefix = f"a100-ironmule-http-{stamp}-"
    paths = {p.stem.removeprefix(prefix): p for p in ARCHIVE.glob(prefix + "*.jsonl")}
    assert paths.keys() == settings.keys() == stress.keys()
    for label, path in paths.items():
        run = read(path)
        data = settings[label]
        gate = data["split_kv"]
        assert all(wave["label"] == label for wave in run)
        expected = 1 + sum(len(wave["generation"]) + 18 for wave in run)
        assert data["http"] == {"device": "gpu", "completed_requests": expected,
                                "failed_requests": 0, "cancelled_requests": 0}
        assert data["seqs"] == 32 and data["fresh_stages"] >= 4
        assert data["seq_ctx"] == (1280 if label in ("short", "chat", "balanced", "swift") else 2048)
        assert data["cublas_min_rows"] == (256 if label == "chat" else 128)
        assert data["settings"]["kv_unified"] is False
        assert gate["passes"] and gate["chunks"] == 16 and gate["interval"][1] <= 1.005
        assert gate["factual"]["passes"] and gate["factual"]["candidate_correct"] == 18
        trial = data.get("trial", {})
        assert verify(trial, gate.get("prefill_calls"))
        assert trial.get("rotation", 0) == {
            "base": 0, "rotate": 1, "full": 5, "mix": 6, "short": 4, "chat": 4, "balanced": 7, "swift": 8,
        }[label]
        if trial:
            assert int(trial["min_rows"]) == data["cublas_min_rows"]
        assert bool(data["settings"].get("kv_q8")) == (label == "full")
        assert data["prefix_reuse"] == trial.get("prefix_reuse", True)
        assert [x["width"] for x in stress[label]] == [8, 32, 1, 8, 32]
        for x in stress[label][:2]:
            assert 36 - len(set(x["missed"])) == x["score"]


@pytest.mark.parametrize("path", sorted(ARCHIVE.glob("a100-recovery-20261212*.json")))
def test_overload_evidence_includes_post_burst_answers(path):
    report = json.loads(path.read_text())
    rows = report["waves"]
    assert [row["width"] for row in rows] == [1, 8, 32, 64, 8, 1]
    assert len({row["seed"] for row in rows}) == len(rows)
    for row in rows:
        assert row["requests"] == max(8, row["width"])
        assert row["checks"] == 18 and row["missed"] == []
        assert row["finish"] == {"length": row["requests"]}
        assert row["completion_tokens"] == row["requests"] * row["limit"] and row["limit"] == 64
        assert row["tokens_per_second"] == pytest.approx(row["completion_tokens"] / row["wall_s"])
    assert report["delta"] == {"completed_requests": sum(row["requests"] + row["checks"] for row in rows),
                               "failed_requests": 0, "cancelled_requests": 0}


@pytest.mark.parametrize("label", ("mix", "short"))
def test_failed_factual_wave_disqualifies_profile_even_when_median_rates_beat_the_last_archive(label):
    result = compare(ARCHIVE / f"a100-ironmule-http-20261212-{label}.jsonl")
    assert result["clients"][32]["repeats"][-1]["missed"] == ["20263169:arithmetic-2"]
    assert result["plus_10_percent"]["all_loads_by_pod"][21] == {
        "throughput_met": True, "ttft_p95_no_worse": True, "matches_quality": False, "meets_all": False,
    }


@pytest.mark.parametrize("field,conflict", [("quality", "18/18"), ("missed", []), ("tok_s", 999)])
def test_ambiguous_measurements_are_rejected_even_when_the_last_value_is_valid(tmp_path, field, conflict):
    rows = (ARCHIVE / "a100-ironmule-http-20261212-mix.jsonl").read_text().splitlines()
    rows[-1] = json.dumps({field: conflict})[:-1] + "," + rows[-1][1:]
    path = tmp_path / "duplicate.jsonl"
    path.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="line 9 duplicate JSON field"):
        compare(path)


@pytest.mark.parametrize("profile,label", [
    ("rotate", "rotate"), ("wide", "full"), ("bounded", "mix"), ("short", "short"), ("chat", "chat"),
    ("balanced", "balanced"), ("swift", "swift"),
])
def test_preparation_dry_run_uses_the_measured_flags_without_renting_or_writing(profile, label, tmp_path, capsys, monkeypatch):
    from lab.pk1.rotate import prepare

    target = tmp_path / "private workspace"
    monkeypatch.setattr(prepare, "preflight", lambda: pytest.fail("dry run accessed GPU"))
    monkeypatch.setattr(prepare.subprocess, "run", lambda *a, **k: pytest.fail("dry run launched a build"))
    assert prepare.main(["--output", str(target), "--profile", profile, "--dry-run"]) == 0
    assert not target.exists()
    captured = capsys.readouterr()
    assert ("failed a factual check" in captured.err) == (profile in ("bounded", "short"))
    output = captured.out
    flags = dict(re.findall(r"^  (IRONMULE_\w+)=(\d+)$", output, re.MULTILINE))
    assert flags["IRONMULE_ROTATE"] == {
        "rotate": "1", "wide": "5", "bounded": "6", "short": "4", "chat": "4", "balanced": "7", "swift": "8",
    }[profile]
    assert flags["IRONMULE_GGML_MAX_SEQS"] == "32"
    assert flags["IRONMULE_GGML_SEQ_CTX"] == ("1280" if profile in ("short", "chat", "balanced", "swift") else "2048")
    assert flags["IRONMULE_CUBLAS_MIN_ROWS"] == ("256" if profile == "chat" else "128")
    assert flags["IRONMULE_GGML_GATHER_BURST_QUIET_MS"] == ("20" if profile == "swift" else "25")
    assert ("tune.cu" in output) == (profile == "rotate")
    measured = json.loads((ARCHIVE / "a100-settings-20261212.json").read_text()).get(label)
    if measured:
        assert int(flags["IRONMULE_GGML_GATHER_BURST_QUIET_MS"]) == measured["burst_quiet_ms"]
        assert int(flags["IRONMULE_GGML_SEQ_CTX"]) == measured["seq_ctx"]
        assert int(flags["IRONMULE_CUBLAS_MIN_ROWS"]) == measured["cublas_min_rows"]
        assert int(flags["IRONMULE_ROTATE"]) == measured["trial"]["rotation"]
        assert bool(int(flags["IRONMULE_EARLY_PREFILL"])) == measured["early_prefill"]
        assert bool(int(flags.get("IRONMULE_GGML_PREFIX_REUSE", "1"))) == measured["prefix_reuse"]


def test_holdout_has_no_repeated_questions_or_archive_overlap():
    from collections import Counter

    from lab.pk1.rotate.holdout import questions

    prior = {c.prompt for r in read(ARCHIVE / "a100-ironmule-http-20261212-rotate.jsonl") for c in cases(r["seed"])}
    for seed in [0, 7309, 7333, *(row["seed"] for row in json.loads(
            (ARCHIVE / "a100-recovery-20261212.json").read_text())["waves"])]:
        prior.update(c.prompt for c in cases(seed))
    group = questions()
    assert len(group) == len({c.key for c in group}) == len({c.prompt for c in group}) == 180
    assert prior.isdisjoint(c.prompt for c in group)
    for i in range(0, 180, 18):
        assert Counter(c.category for c in group[i:i + 18]) == {"extraction": 9, "arithmetic": 9}


def test_holdout_reports_incorrect_answers_and_censored_requests(monkeypatch):
    from lab.pk1.rotate import holdout

    before = {"completed_requests": 999, "failed_requests": 0, "cancelled_requests": 0}
    after = {"completed_requests": 1179, "failed_requests": 0, "cancelled_requests": 0}
    statuses = iter([before, after])
    monkeypatch.setattr(holdout, "health", lambda url: next(statuses))
    expected = {c.prompt: c.expected for c in holdout.questions()}

    def batch(engine, server, prompts, width, limit, deadline):
        assert len(prompts) == 18 and all(p in expected for p in prompts)
        return [{"finish_reason": "stop", "text": expected[p]} for p in prompts[:-1]] + [
            {"finish_reason": "length", "text": "incomplete"}], .1

    monkeypatch.setattr(holdout.compare, "batch", batch)
    report = holdout.run({"base_url": "local"})
    assert report["delta"]["completed_requests"] == 180
    assert len(report["waves"]) == 10
    for row in report["waves"]:
        assert row["missed"] == [row["cases"][-1]]
        assert row["finish"] == {"length": 1, "stop": 17}


@pytest.mark.parametrize("path", sorted(ARCHIVE.glob("a100-holdout-20261212*.json")))
def test_holdout_archive_records_the_exact_fresh_questions(path):
    import hashlib

    from lab.pk1.rotate.holdout import questions

    record = json.loads(path.read_text())
    group = questions()
    assert record["prompt_sha256"] == hashlib.sha256(json.dumps([c.prompt for c in group]).encode()).hexdigest()
    assert record["delta"] == {"completed_requests": 180, "failed_requests": 0, "cancelled_requests": 0}
    assert [key for row in record["waves"] for key in row["cases"]] == [c.key for c in group]
    for row in record["waves"]:
        assert len(row["cases"]) == sum(row["finish"].values()) == 18
        assert row["missed"] == [key for key in row["cases"] if key in row["missed"]]
