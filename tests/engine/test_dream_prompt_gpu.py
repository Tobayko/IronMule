"""The CUPTI evidence supports shape costs, never a service comparison."""

import json
from collections import Counter

import pytest

from lab.portable_gpu import dream_noise_http
from lab.portable_gpu import dream_prompt_gpu as profile


def test_cross_check_widths_with_the_first_wave_in_every_archived_control():
    history = dream_noise_http.history()
    for group in ("main", "separate"):
        for study in history[group]:
            for attempt in study["attempts"]:
                for r in attempt["rounds"]:
                    for arm in (0, 2):
                        observed = Counter(x[0] for x in r["mixed_requests"][arm][:16])
                        assert observed == profile.WIDTHS[r["seed"]]


def test_both_release_patterns_keep_distinct_clock_origins():
    report = profile.analyze()
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["phase"] == "prefill" and report["launches_per_group"] == 39
    assert report["seeds"].keys() == {"44021", "44117"}
    for seed, pair_ns, single_ns, split_ns, grouped in [
        (
            "44021",
            29640965,
            12028650,
            15673776,
            {"2+14": 10041767, "mixed16": 10006498},
        ),
        (
            "44117",
            29765672,
            11944781,
            15643496,
            {"2+14": 10040446, "mixed16": 10020642},
        ),
    ]:
        d = report["seeds"][seed]
        same = d["same_wave_55"]
        assert same["pair"] == {"groups": 2, "sum_ns": pair_ns}
        assert same["single"] == {"groups": 1, "sum_ns": single_ns}
        assert same["difference_ns"] == pair_ns / 2 - single_ns
        assert d["cross_wave_26"].keys() == grouped.keys()
        for panel, ns in grouped.items():
            alt = d["cross_wave_26"][panel]
            assert alt["single_mean_ns"] == split_ns / 2
            assert alt["pair_mean_ns"] == ns
            assert alt["difference_ns"] == ns - split_ns / 2
    for field in (
        "ttft_measured",
        "matched_prompts",
        "http_comparison",
        "serving_authorized",
        "g2",
        "causal_proof",
        "launch_authorized",
    ):
        assert report[field] is False


def test_digest_checked_before_parsing(monkeypatch, tmp_path):
    p = tmp_path / "altered.json"
    p.write_bytes(profile.DATA.read_bytes() + b" ")
    monkeypatch.setattr(profile, "DATA", p)
    with pytest.raises(ValueError, match="digest"):
        profile.analyze()


@pytest.mark.parametrize(
    "fault",
    [
        "decode",
        "symbol",
        "grid",
        "block",
        "layers",
        "duplicate",
        "width",
        "sum",
        "release",
        "outside",
        "calls",
    ],
)
def test_refuse_misattribution_even_after_parsing(fault):
    waves = json.loads(profile.DATA.read_bytes())["waves"]
    wave = waves["44021-7+9"]
    phase = wave["phases"]["prefill"]
    launch = phase["leading_shapes"][0]
    if fault == "decode":
        wave["phases"]["prefill"] = wave["phases"]["decode"]
    elif fault == "symbol":
        phase["leader"] = waves["44021-copy2"]["phases"]["prefill"]["leader"]
    elif fault == "grid":
        launch["grid"][1] = 16
    elif fault == "block":
        launch["block"][1] = 4
    elif fault == "layers":
        launch["count"] -= 1
    elif fault == "duplicate":
        launch["count"] //= 2
        ns = launch["ns"]
        launch["ns"] = ns // 2
        phase["leading_shapes"].append(dict(launch, ns=ns - ns // 2))
    elif fault == "width":
        launch["grid"][0] += 1
    elif fault == "sum":
        launch["ns"] += 1
    elif fault == "release":
        waves["44021-7+9"] = waves["44021-2+14"]
    elif fault == "outside":
        wave["outside"]["count"] += 1
    else:
        phase["calls"] += 1
    with pytest.raises(ValueError, match="unverified"):
        profile._seed(waves, 44021)
