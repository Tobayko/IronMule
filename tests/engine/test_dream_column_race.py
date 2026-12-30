"""Synthetic negative controls for the host race. Never a source of timings."""

from __future__ import annotations

import copy
import itertools
from fractions import Fraction as F

import pytest

from lab.portable_gpu import dream_column_forecast as model
from lab.portable_gpu import dream_column_race as race
from lab.portable_gpu import dream_column_review as audit

d = race.stock


def encode(obj):
    return d.encode(obj) + b"\n"


def digest(x):
    return d.digest(d.encode(x))


def build(checked):
    extra = race.host.CHECKED if checked else ()
    return {
        "source": audit.SOURCE,
        "binary": digest(["fake", checked]),
        "flags": [
            *race.host.FLAGS,
            *extra,
            "-DINDEPENDENT=0",
            "/probe.cpp",
            "-lcrypto",
            "-o",
            "/out/cpu",
        ],
    }


def synthetic():
    config = audit.designs()
    preflight = []
    for i in race.TRAIN + race.HELD:
        preflight.append(
            {
                "panel": i,
                "part": None,
                "output": race.oracle.PANELS[i],
                "input": digest([i, "pre"]),
                "order": d.digest(bytes(range(5))),
                "calls": 5,
                **config[i],
            }
        )
    proof = {
        "preflight": preflight,
        "build": build(True),
        "plans": audit.PLANS,
        "control": {"panel": 6, "rejected": True, "input": digest("bad")},
    }

    def phase(held):
        ids = race.HELD if held else race.TRAIN
        rows = []
        for i, part in itertools.product(ids, (0, 1)):
            cfg = config[i]
            series = race.schedule(i, part)
            output = race.oracle.PANELS[i]
            blob = bytearray()
            for index, label in enumerate(series):
                owner = cfg["aliases"][label]
                duration = 1000000 + 1000 * i - 1000 * owner
                blob += race.REPLY.pack(
                    index,
                    label,
                    owner,
                    *cfg["counts"][label],
                    duration,
                    duration - 100,
                    bytes.fromhex(output),
                )
            windows = race.decode(
                bytes(blob),
                i,
                part,
                [
                    (k, c, b"")
                    for k, c in zip(cfg["aliases"], cfg["counts"], strict=True)
                ],
            )
            rows.append(
                {
                    "panel": i,
                    "part": part,
                    "calls": len(series),
                    "order": d.digest(series),
                    "output": output,
                    **cfg,
                    "input": digest([i, part]),
                    "raw": d.digest(blob),
                    "elapsed_ns": 190000000,
                    "windows": windows,
                }
            )
        return {
            "schema": "ironmule.column-race/1",
            "manifest": race.binding.MANIFEST,
            "evidence": race.oracle.EVIDENCE,
            "preflight": digest(proof),
            "held": held,
            "cpu": 2,
            "order": list(ids),
            **audit.NOT_RUN,
            "build": build(False),
            "rows": rows,
            "elapsed_ns": 4 * 10**9,
        }

    return proof, phase(False), phase(True)


def test_separated_shapes_same_budget_and_zero_advantage_on_ties():
    pre, train, test = synthetic()
    tr, te = encode(train), encode(test)
    forecasts = model.forecast(tr, pre)
    result = model.score(tr, te, pre, encode(forecasts))
    assert result["choices"] == 4 and result["panels"] == 8
    assert result["evidence_of_advantage"] is False
    assert not result["accepted"] and not result["gpu"]
    for first, second in result["metrics"].values():
        assert F(*first["probes"]) == 1 and F(*second["probes"]) == F(3, 2)
    assert F(*result["metrics"]["fixed"][0]["regret_ppm"]) == 0
    assert F(*result["metrics"]["random"][0]["regret_ppm"]) > 0
    assert all(
        len(item["strategy"]["random"]) in (1, 24) for item in forecasts["predictions"]
    )
    with pytest.raises(ValueError):
        model.forecast(te, pre)
    with pytest.raises(ValueError):
        model.score(tr, tr, pre, encode(forecasts))
    forecasts["predictions"][0]["arms"].pop()
    with pytest.raises(ValueError):
        model.score(tr, te, pre, encode(forecasts))


def test_aliases_and_clock_damage_are_not_evidence():
    pre, train, _ = synthetic()
    result = audit.replay(encode(train), pre, held=False)
    assert [t["distinct"] for t in result[0]["trials"]] == [True, False, False, False]
    assert sum(t["strict"] for t in result[0]["trials"]) == 1
    assert result[0]["reuse_vs_both"] is None
    for mutate in (
        lambda x: x["rows"][0]["aliases"].__setitem__(1, True),
        lambda x: x["rows"][1]["counts"][0].__setitem__(0, 20),
        lambda x: x["rows"][3]["windows"][2].__setitem__(1, 100),
        lambda x: x["rows"][5]["windows"].pop(),
        lambda x: x["rows"][4].update(order=digest("wrong")),
        lambda x: x["rows"][8].update(input=x["rows"][0]["input"]),
        lambda x: x["rows"][2].update(elapsed_ns=1),
        lambda x: x["rows"][3].update(output=x["rows"][0]["output"]),
        lambda x: x.update(g2=0),
        lambda x: x.update(elapsed_ns=1),
        lambda x: x["build"].update(binary=pre["build"]["binary"]),
        lambda x: x["build"]["flags"].append("-ffast-math"),
    ):
        changed = copy.deepcopy(train)
        mutate(changed)
        with pytest.raises(ValueError):
            audit.replay(encode(changed), pre, held=False)


def test_one_slow_tail_or_over_budget_probe_cannot_get_credit():
    triples = []
    for i, o in itertools.product(range(11), d.ORDERS):
        times = [[100, 95] if ch == "A" else [80, 70] for ch in o]
        if o == "BAA" and i == 10:
            times[0][0] = 101
        triples.append((i, o, times))
    records, _ = audit.compare(triples)
    assert len(records) == 8 and sum(r["pass"] for r in records) == 6
    assert all(r["median_delta_ppm"] < 0 for r in records)
    costly = {
        1: {"ns": model.CAP_NS + 1, "strict": True, "gain": 1000},
        2: {"ns": 1, "strict": True, "gain": 500},
    }
    row = model.cost([1, 2], costly, 2)
    assert (
        row["success"] == 0 and row["probes"] == 1 and row["spent_ns"] == model.CAP_NS
    )
    assert row["regret_ppm"] == 1000
    with pytest.raises(ValueError):
        model.cost([1, 1], costly, 2)
