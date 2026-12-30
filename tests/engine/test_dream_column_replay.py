"""Independently check the released CPU observation count and every rank debit."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from statistics import median

import pytest

from lab.portable_gpu import dream_column_replay as replay

path = Path(replay.__file__).parent / "results/q4k-host-race-20261230.json"


def test_recover_two_controls_all_tails_and_held_out_choice_counts():
    content = path.read_bytes()
    rows, forecast = replay.review(content)
    doc = json.loads(content)
    assert sorted(p["panel"] for p in rows) == list(range(16))
    assert forecast["panels"] == 8 and forecast["choices"] == 4
    captured = []
    for split, expected in (("train", set(range(8))), ("holdout", set(range(8, 16)))):
        block = doc[split]
        assert set(block["order"]) == expected
        for half in block["rows"]:
            assert len(half["windows"]) == [125, 149][half["part"]]
            captured.extend(half["windows"])
    assert len(captured) == 4384
    for p in rows:
        for index, trial in enumerate(p["trials"], 1):
            checks = trial["checks"]
            assert {(c["order"], c["clock"], c["control"]) for c in checks} == {
                (order, clock, control)
                for order in ("ABA", "BAA")
                for clock in ("wall", "cpu")
                for control in (0, 1)
            }
            ratios = []
            passed = p["aliases"][index] == index
            for check in checks:
                b, a = check["candidate_ns"], check["control_ns"]
                ratios.append(Fraction(b[0], a[0]))
                assert b[2] == b[1] >= b[0] > 0 and a[2] == a[1] >= a[0] > 0
                assert check["pass"] == (b[0] < a[0] and b[2] <= a[2])
                passed &= check["pass"]
            assert trial["strict"] == passed
            assert median(ratios) == Fraction(*trial["ratio"])
            assert trial["gain"] == (-min(trial["worst"], 0) if passed else 0)
    assert not any(
        [forecast["gpu"], forecast["service"], forecast["g2"], forecast["accepted"]]
    )


def test_uniform_random_regret_and_common_resource_ceilings():
    data = path.read_bytes()
    with pytest.raises(ValueError):
        replay.review(data.replace(b'"cpu":2', b'"cpu":3', 1))
    rows, score = replay.review(data)
    for result, report in zip(rows[8:], score["per_panel"], strict=True):
        distinct = [r for r in result["trials"] if r["distinct"]]
        cap = replay.model.CAP_NS
        best = max(r["gain"] for r in distinct)
        gains = sum(r["gain"] for r in distinct if r["ns"] <= cap)
        assert Fraction(*report["random"][0]["regret_ppm"]) == best - Fraction(
            gains, len(distinct)
        )
        for first, second in report.values():
            assert (
                0 < Fraction(*first["spent_ns"]) <= Fraction(*second["spent_ns"]) <= cap
            )
            assert (
                0 <= Fraction(*second["regret_ppm"]) <= Fraction(*first["regret_ppm"])
            )
            assert 1 == Fraction(*first["probes"]) <= Fraction(*second["probes"]) <= 2


def test_published_host_tables_include_failures_aliases_and_time_charged():
    """Catch a best-of-controls substitution or a changed denominator in the docs."""
    root = path.parents[3]
    lab = (root / "docs/LAB.md").read_text()
    perf = (root / "docs/PERFORMANCE_MODEL.md").read_text()
    verdict = replay.summarize(*replay.review(path.read_bytes()))
    for method in ("narrow", "pair", "both", "reuse"):
        cells = [method.title()]
        for group in ("joint52", "joint110", "new"):
            trial = verdict["groups"][group][method]
            n, ok = trial["distinct"], trial["strict"]
            t = trial["typical_worst_median_ppm"]
            if n:
                delta = ("+" if t > 0 else "") + f"{t / 10000:.2f}"
                cells.append(f"{delta}%, {ok}/{n}")
            else:
                cells.append("Same work")
        assert lab.count("| " + " | ".join(cells) + " |") == 1
    labels = {
        "learned": "Calibrated",
        "no_history": "No history",
        "lanes": "Lane count",
        "fixed": "Training only",
        "native_first": "Native first",
        "grid": "Grid",
        "coordinate": "Coordinate",
        "random": "Random",
    }
    for key, label in labels.items():
        first, second = verdict["decision_metrics"][key]
        ns = second["ns_per_improvement"]
        cells = [
            label,
            f"{first['regret_ppm'] / 10000:.3f} pp",
            f"{second['regret_ppm'] / 10000:.3f} pp",
            f"{100 * first['success']:.2f}%",
            f"{ns / 1e9:.2f} s" if ns is not None else "None",
        ]
        assert perf.count("| " + " | ".join(cells) + " |") == 1
