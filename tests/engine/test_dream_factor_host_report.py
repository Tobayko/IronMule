"""Cross-check what the VNNI receipt proves and what it cannot authorize."""

from __future__ import annotations

import json
from statistics import median

import pytest

from lab.portable_gpu import dream_factor_host_report as report

audit = report.review


def test_recover_native_clocks_without_using_an_inferred_group_pass():
    raw = report.DATA.read_bytes()
    result = report.inspect(raw)
    doc = json.loads(raw)
    assert not any(
        result[k]
        for k in (
            "service",
            "gpu",
            "accepted",
            "cause_confirmed",
            "g2",
            "fresh_holdout",
            "max_proposals",
        )
    )
    assert result["primary"] == "joint" and len(result["panels"]) == 16
    assert (
        len(doc["preflight"]["preflight"]) == 16
        and doc["preflight"]["control"]["rejected"]
    )
    assert doc["build"]["binary"] != doc["preflight"]["build"]["binary"]
    assert sum(r["calls"] for r in doc["rows"]) == 4384
    for j, item in enumerate(result["panels"]):
        i = item["id"]
        slots = {}
        for part in range(2):
            row = doc["rows"][2 * j + part]
            assert row["panel"] == i and row["part"] == part
            labels = audit.host.schedule(i, part)
            for start in range(5, len(labels), 3):
                triple = labels[start : start + 3]
                arm = max(triple)
                k = triple.index(arm)
                assert k in (0, 1) and arm > 0 and triple.count(0) == 2
                times = row["windows"][start : start + 3]
                for t in (0, 1):
                    group = slots.setdefault((arm, k, t), [[], [], []])
                    group[0].append(times[k][t])
                    group[1].append(times[1 - k][t])
                    group[2].append(times[2][t])
        assert len(slots) == 16 and all(
            len(x) == 11 for group in slots.values() for x in group
        )
        for arm, reason in enumerate(item["decision"], 1):
            pairs = [
                (b, a)
                for (s, _, _), (b, *controls) in slots.items()
                if s == arm
                for a in controls
            ]
            typical = all(median(b) < median(a) for b, a in pairs)
            tails = all(max(b) <= max(a) for b, a in pairs)
            assert (
                reason
                == {
                    (True, True): "pass",
                    (True, False): "tail",
                    (False, True): "median",
                    (False, False): "both",
                }[typical, tails]
            )


def test_reject_reused_order_missing_edge_mutated_timer_and_fake_service_claim():
    raw = report.DATA.read_bytes()
    with pytest.raises(ValueError):
        report.inspect(raw + b" ")
    for key in ("g2", "accepted", "fresh_holdout"):
        with pytest.raises(ValueError):
            audit.replay(dict(json.loads(raw), **{key: True}))
    for change in ("timer", "control", "dispatch", "swapped", "proof"):
        doc = json.loads(raw)
        a, b = doc["rows"][:2]
        if change == "timer":
            a["windows"][12][1] += 1
        elif change == "control":
            b["windows"].pop()
        elif change == "dispatch":
            a["tiles"] += 1
        elif change == "swapped":
            doc["rows"][:2] = [b, a]
        else:
            doc["preflight"]["control"]["rejected"] = False
        with pytest.raises(ValueError):
            audit.replay(doc)


def test_documented_factor_controls_cover_every_predeclared_group():
    summary = report.inspect(report.DATA.read_bytes())["summary"]
    lab = (report.DATA.parents[3] / "docs/LAB.md").read_text()
    for arm in ("blocked", "shuffle", "packed", "joint"):
        cells = [arm.title()]
        for name in ("52", "110", "other"):
            point = summary[name][arm]
            n = point["n"]
            assert sum(point["counts"].values()) == n
            delta = median(point["worst_medians_ppm"])
            signed = ("+" if delta > 0 else "") + f"{delta / 10000:.2f}"
            cells.append(f"{signed}%, {point['counts']['pass']}/{n}")
        assert lab.count("| " + " | ".join(cells) + " |") == 1
