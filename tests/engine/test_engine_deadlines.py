"""Falsifiable CPU accounting with synthetic clocks. These tests are not benchmarks."""

import json
from copy import deepcopy

import pytest

from ironmule import engine_deadlines as planner
from ironmule import engine_evidence as stream
from ironmule._experience_store import encode, sha


def _wave(arm, tick, early):
    trial = arm == "bundle"
    return {
        "arm": arm,
        "start": tick,
        "span": 300 if trial else 320,
        "wall": 250 if trial else 265,
        "prefill": 160 if trial else 172,
        "first": [early, 196] if trial else [98, 210],
        "finish": [239, 243] if trial else [249, 252],
        "cpu": 380 if trial else 399,
        "initial": 25 if trial else (0 if arm in ("off", "sparse") else 29),
        "prefills": [
            {
                "begin": 5,
                "end": 85,
                "slots": [0],
                "saved": 2,
                "wall": [5, 30, 3, 7],
                "cpu": [8, 51, 5, 12],
            },
            {
                "begin": 110,
                "end": 190,
                "slots": [1],
                "saved": 0,
                "wall": [20, 2, 35, 3],
                "cpu": [27, 4, 50, 5],
            },
        ]
        if trial
        else [],
    }


def _design():
    data = {
        "identity": {k: sha(k.encode()) for k in stream.IDENTITIES},
        "schema": stream.FORMAT,
        "orders": list(stream.ORDERS),
        "controls": list(stream.CONTROLS),
        "families": list(stream.FAMILIES),
        "tasks": [
            {
                "split": split,
                "lengths": [53, 43],
                "sample": sha(split.encode()),
                "blocks": [],
            }
            for split in stream.SPLITS
        ],
    }
    tick = 1000
    for cycle in range(3):
        for task in data["tasks"]:
            for slot in range(6):
                base = stream.CONTROLS[(slot + cycle) % 6]
                roles = [base, "bundle", base, "bundle", base, base]
                runs = [_wave(c, tick + j * 400, 103) for j, c in enumerate(roles)]
                tick += 2400
                task["blocks"].append(
                    {"control": base, "cycle": cycle, "slot": slot, "runs": runs}
                )
    return data


def _bytes(data):
    return encode(data) + b"\n"


def _replay(data):
    payload = _bytes(data)
    return planner.report(payload, sha(payload))


def test_held_out_clock_change_does_not_change_the_selected_investigation():
    data = _design()
    first = _replay(data)
    summary, detail = planner.study(data)
    assert first == summary and json.loads(encode(detail)) == detail
    assert first["selection"]["observations"] == 108
    assert first["plan"]["choice"] == "dense"
    # Summed operator time would incorrectly pick sparse. Its later 35 ticks
    # cannot repair an earlier delivery, even if they disappear entirely.
    assert first["plan"]["exposure_baseline"] == "sparse"
    assert first["selection"]["bounds"]["sparse"]["outside"] == 36
    assert first["selection"]["bounds"]["dense"]["needed_ppm"] == 166667
    assert first["selection"]["bounds"]["initial"]["outside"] == 36
    assert first["selection"]["bounds"]["initial+dense"]["needed_ppm"] == 142858
    assert first["selection"]["incremental"]["sham"]["operator_faster_time_miss"] == 6
    for block in data["tasks"][1]["blocks"]:
        for row in block["runs"]:
            if row["arm"] == "bundle":
                row["first"][0] = 97
    revised = _replay(data)
    assert revised["selection_sha256"] == first["selection_sha256"]
    assert revised["selection"] == first["selection"]
    assert revised["holdout"]["per_control"]["sham"]["order_pairs"] == 3
    assert revised["holdout"] != first["holdout"]
    assert not revised["activation_allowed"] and not revised["actual_cause_proven"]


def test_strict_integer_time_accounting_even_above_float_precision():
    assert planner._floor(-1, 0) == 0
    assert planner._floor(0, 0) == planner.BEYOND
    assert planner._floor(0, 40) == 1
    assert planner._floor(121, 121) == planner.BEYOND
    assert planner._floor(120, 121) == 991736
    t = 2**58
    a, b, c = _design()["tasks"][0]["blocks"][0]["runs"][:3]
    for row in (a, b, c):
        row["first"] = [x + t for x in row["first"]]
        row["finish"] = [x + t for x in row["finish"]]
        row["wall"] += t
        row["span"] += t
    b["first"] = [t + 97, t + 210]
    proof = planner.direction((a, b, c))
    assert proof["margins"]["ttft_median_x2"] == 1
    assert proof["positions"]["first1"] == "tie"


def test_binding_and_timing_cannot_be_forged_by_rehashing_an_incomplete_panel():
    data = _design()
    for failure in (
        "gap",
        "arm",
        "cross_case",
        "order",
        "work",
        "slots",
        "cpu",
        "metadata",
        "schema",
        "sample",
        "role",
        "misaligned_control",
    ):
        changed = deepcopy(data)
        a, b = changed["tasks"]
        block = a["blocks"][2]
        x, y, z = block["runs"][:3]
        p = y["prefills"][0]
        if failure == "gap":
            a["blocks"].pop()
        if failure == "arm":
            block["runs"].reverse()
        if failure == "cross_case":
            b["blocks"][0]["runs"][0]["start"] = a["blocks"][0]["runs"][0]["start"]
        if failure == "order":
            z["start"] = y["start"] + y["span"] - 1
        if failure == "work":
            p["saved"] = 1
        if failure == "slots":
            p["slots"] = [1]
        if failure == "cpu":
            p["cpu"][0] = y["cpu"]
        if failure == "metadata":
            p["begin"] = True
        if failure == "schema":
            x["override"] = True
        if failure == "sample":
            b["sample"] = a["sample"]
        if failure == "role":
            z["arm"] = "bundle"
        if failure == "misaligned_control":
            block["slot"] = 1
        with pytest.raises(ValueError):
            _replay(changed)
    data["tasks"][1]["blocks"][0]["runs"][1]["first"][0] = 99
    with pytest.raises(ValueError):
        planner.report(_bytes(data), sha(_bytes(_design())))


def test_overhead_in_other_work_is_kept_against_the_faster_wall_reference():
    rows = _design()["tasks"][0]["blocks"][4]["runs"][:3]
    a, _b, c = rows
    a["initial"] = 55
    c["wall"] = 246
    c["initial"] = 34
    c["finish"] = [240, 241]
    proof = planner.direction(rows)
    assert proof["effect"] == {
        "control": "AA",
        "initial_ns": 9,
        "other_ns": -13,
        "wall_ns": -4,
        "beats_both_initial": True,
    }
    assert proof["positions"]["wall"] == "between"
    assert not proof["all_checks"]


def test_cli_is_read_only_even_when_every_clock_improves(tmp_path, capsys):
    from ironmule_product.cli import dream_cmd

    study = _design()
    for task in study["tasks"]:
        for block in task["blocks"]:
            for row in block["runs"]:
                if row["arm"] == "bundle":
                    row["first"][0] = 97
                    row["prefills"][0]["saved"] = 0
    payload = _bytes(study)
    state = tmp_path / "unused"
    file = tmp_path / "input.json"
    file.write_bytes(payload)
    args = [
        "--state-dir",
        str(state),
        "--engine-check",
        str(file),
        "--sha256",
        sha(payload),
    ]
    assert dream_cmd(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert not result["stored"] and not result["launch_authorized"] and not result["g2"]
    assert result["plan"]["action"] == "pause"
    control = result["holdout"]["per_control"]["both"]
    assert (
        control["all_clocks"] == 6
        and control["with_effect"] == 0
        and control["no_work_removed"] == 6
    )
    for rogue in (
        ["--through", "1"],
        ["--previous", "x"],
        ["--wave", "53"],
        ["--capacity", "2"],
        ["--control-risk", str(file)],
    ):
        with pytest.raises(SystemExit) as exc:
            dream_cmd(args + rogue)
        assert exc.value.code == 2
    assert not state.exists() and file.read_bytes() == payload


def test_width_boundary_distinguishes_inactive_parent_from_missing_ledger():
    # A too-wide group uses the original fallback. Its costs remain in
    # whole prefill, with no attributed grouped clocks. No other hole is legal.
    data = _design()
    first = data["tasks"][0]
    first["lengths"][0] = 128
    _replay(data)
    for block in first["blocks"]:
        for row in block["runs"]:
            if row["arm"] == "bundle":
                for clock in ("wall", "cpu"):
                    row["prefills"][0][clock][-1] = 0
    with pytest.raises(ValueError):
        _replay(data)
    first["lengths"][0] = 129
    report = _replay(data)
    assert report["selection"]["bounds"]["parent"]["outside"] == 36
    for field in ("wall", "cpu"):
        for i in range(4):
            altered = deepcopy(data)
            item = altered["tasks"][0]["blocks"][0]["runs"][1]["prefills"][0]
            item[field][i] = 0 if i != 3 else 1
            with pytest.raises(ValueError):
                _replay(altered)
