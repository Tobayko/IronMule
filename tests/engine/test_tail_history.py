"""Regrade synthetic requests and contrast the reader with the public FIFO summary."""
import json
import sys
from pathlib import Path

import pytest
from test_load_memory import _rebind, study  # noqa: F401
from test_paired_watch import archive  # noqa: F401

from ironmule import load_memory, mixed_policy
from ironmule._experience_store import encode, sha
from lab.portable_gpu import paired_35b, paired_watch, tail_history

PUBLIC = Path(__file__).resolve().parents[2] / "lab/portable_gpu/results/rtx-a6000-mixed-fifo-20261220.json"


def _record(period):
    """Rebuild the measurement format directly from request rows."""
    data = {}
    for arm in period["arms"]:
        result = arm["result"]
        metrics = paired_35b._summarize(result["copy_waves"])
        metrics["quality"] = paired_35b._metrics(result["quality_waves"])
        for panel in metrics.values():
            assert panel.pop("accuracy") == 1
        data[arm["name"]] = metrics
    gains = {}
    for k, panel in data["B"].items():
        gains[k] = {}
        for m, value in panel.items():
            higher = m in paired_35b.HIGHER
            ref = (max if higher else min)(data["A"][k][m], data["AA"][k][m])
            gains[k][m] = (value - ref if higher else ref - value) / ref
    return {"seed": period["seed"], "order": list(data), "per_load": data, "relative_gains": gains}


@pytest.fixture
def comparison(archive):  # noqa: F811
    # Each mixed p95 beats only the weaker control. The faster control
    # switches between orders. A single delayed request changes the tail.
    archive["scope"]["runtime"]["mixed_policy"] = mixed_policy.VERSION
    for i, period in enumerate(archive["rounds"]):
        for arm in period["arms"]:
            result = arm["result"]
            if arm["name"] == "B":
                result["quality_waves"][0]["requests"][0]["ttft_ms"] = 48. if not i else 47.
                if not i:
                    four = next(w for w in result["copy_waves"] if w["width"] == 4)
                    four["requests"][0]["ttft_ms"] = 49.
                    result["metrics"] = paired_35b._summarize(result["copy_waves"])
            elif i and arm["name"] == "A":
                for wave in result["quality_waves"]:
                    for request in wave["requests"]:
                        request["ttft_ms"] = 46.
    verdict = paired_watch.judge(archive)
    assert verdict["status"] == "veto" and len(verdict["reasons"]) == 3
    return verdict["rounds"], [_record(p) for p in archive["rounds"]]


def test_switching_stronger_control_and_a_single_delayed_request(comparison):
    gains = tail_history._orders(*comparison)
    assert tail_history._fit(gains, .02) == {"mixed_orders": 2, "four_orders": 1}
    gains[1]["4"]["ttft_p95_ms"] = -.01
    assert tail_history._fit(gains, .02) == {"mixed_orders": 2, "four_orders": 2}


@pytest.mark.parametrize("fault", ["slower control", "gain", "duplicate order", "missing order", "seed", "swapped"])
def test_summary_and_original_receipts_must_agree_even_on_the_slower_control(comparison, fault):
    replay, summary = comparison
    if fault == "slower control":
        summary[1]["per_load"]["AA"]["quality"]["ttft_p95_ms"] += 1
    elif fault == "gain":
        summary[0]["relative_gains"]["4"]["ttft_p95_ms"] *= -1
    elif fault == "duplicate order":
        replay[1], summary[1] = replay[0], summary[0]
    elif fault == "missing order":
        replay.pop()
        summary.pop()
    elif fault == "seed":
        summary[1]["seed"] = summary[0]["seed"]
    else:
        summary[1]["per_load"]["A"], summary[1]["per_load"]["AA"] = (
            summary[1]["per_load"]["AA"], summary[1]["per_load"]["A"])
    with pytest.raises(ValueError):
        tail_history._orders(replay, summary)


@pytest.mark.parametrize("bad", [True, 0, float("inf"), float("nan")])
def test_consistent_invalid_metrics_cannot_supply_a_lesson(comparison, bad):
    replay, summary = comparison
    replay[0]["quality"]["AA"]["ttft_p95_ms"] = bad
    summary[0]["per_load"]["AA"]["quality"]["ttft_p95_ms"] = bad
    with pytest.raises(ValueError):
        tail_history._orders(replay, summary)


@pytest.mark.parametrize(("which", "load", "metric", "gain"), [
    (0, "4", "ttft_p95_ms", 0.), (1, "quality", "ttft_p95_ms", .01),
    (0, "quality", "ttft_p50_ms", 0.), (1, "quality", "output_tps", -.01),
    (1, "aggregate", "output_tps", .02), (1, "16", "per_user_tps", 0.),
    (0, "2", "requests_per_s", -.001), (1, "8", "output_tps", 0.),
])
def test_a_tie_or_single_lost_capacity_invalidates_the_pattern(comparison, which, load, metric, gain):
    gains = tail_history._orders(*comparison)
    gains[which][load][metric] = gain
    assert tail_history._fit(gains, .02) is None


def test_public_summary_shows_the_pattern_but_cannot_replace_archives():
    public = json.loads(PUBLIC.read_bytes())
    counts = []
    for attempt in public["comparisons"][1:]:
        gains = [{k: load_memory._gains(t, k) for k in (*load_memory.LOADS, "aggregate")}
                 for t in attempt["timings"]]
        counts.append(tail_history._fit(gains, .02))
    assert counts == [None, None, {"mixed_orders": 2, "four_orders": 1}]
    with pytest.raises(ValueError):
        tail_history.derive(PUBLIC, sha(PUBLIC.read_bytes()))


def test_cli_checks_pin_and_abstains_on_a_pre_fifo_study(study, tmp_path, monkeypatch, capsys):  # noqa: F811
    study["scope"]["workloads"] = [paired_35b.workload_digest(seed) for seed in paired_35b.SEEDS]
    _rebind(study)
    path = tmp_path / "measurement.json"
    path.write_bytes(encode(study))
    digest = sha(path.read_bytes())
    monkeypatch.setattr(sys, "argv", ["tail_history", str(path), "--sha256", digest])
    tail_history.main()
    assert capsys.readouterr().out == "null\n"
    with pytest.raises(ValueError):
        tail_history.derive(path, "a"*64)
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        tail_history.derive(path, digest)
