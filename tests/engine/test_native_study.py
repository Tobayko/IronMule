"""Adversarial transfer and holdout checks for the native CPU CLI."""

import json
from copy import deepcopy

import pytest

from ironmule import native_study as profile
from ironmule._experience_store import encode, sha


def _trial(stamp, i, role):
    # Artificial disjoint clocks. The observer runs between two faster controls.
    enabled = role in (1, 3)
    timing = 210 if enabled else (192 if role == 2 else 200)
    work = {"dense": 35, "down": 12} if i == 0 else {"dense": 10, "down": 37}
    return {
        "start": stamp,
        "end": stamp + 240,
        "wall": timing,
        "first": [128, 129],
        "finish": [169, 170],
        "observed": enabled,
        "regions": [
            {
                "begin": 16,
                "end": 120,
                "slots": [0, 1],
                "residual": 60,
                "work": work,
                "barriers": 10,
                "gaps": 3,
            }
        ]
        if enabled
        else [],
    }


def _fixture():
    tasks = [
        {
            "split": split,
            "prompts": [sha(f"{i}/{n}".encode()) for n in range(2)],
            "lengths": [55, 55],
            "blocks": [],
        }
        for i, split in enumerate(profile.SPLITS)
    ]
    stamp = 1
    for cycle in range(2):
        for i, task in enumerate(tasks):
            for rank in range(2):
                roles = [_trial(stamp + j * 260, i, j) for j in range(6)]
                task["blocks"].append(
                    {
                        "cycle": cycle,
                        "arm": profile.ARMS[(i + cycle + rank) % 2],
                        "runs": roles,
                    }
                )
                stamp += 6 * 260
    return {
        "schema": profile.FORMAT,
        "identity": {k: sha(k.encode()) for k in profile.KEYS},
        "arms": list(profile.ARMS),
        "orders": list(profile.ORDERS),
        "tasks": tasks,
    }


def _score(data):
    raw = encode(data) + b"\n"
    return profile.report(raw, sha(raw))


def test_held_out_reversal_cannot_select_a_different_operator():
    data = _fixture()
    read = _score(data)
    for result in read["views"].values():
        assert result["family"] == "dense" and result["heldout"]["candidate"] == "down"
        assert (
            result["supports_isolation"]
            and result["evidence"]["both"]["heldout"]["rank"] == 2
        )
    assert (
        read["waves"] == 48
        and read["observer_wall_change"]["bundle"]["vs_faster_control"]["max"]
        == 210 / 192 - 1
    )
    assert read["measured_speedup"] is None and not (
        read["can_launch"] or read["can_promote"] or read["g2"]
    )
    # Change only one held-out mode. This must not change any discovery result.
    for block in data["tasks"][1]["blocks"]:
        if block["arm"] == "bundle":
            for run in block["runs"]:
                if run["observed"]:
                    run["regions"][0]["work"] = {
                        "down": 11,
                        "q8": 12,
                        "q4": 17,
                        "dense": 7,
                    }
    for key, result in _score(data)["views"].items():
        assert result["action"] == "pause" and result["family"] == "dense"
        assert result["discovery"] == read["views"][key]["discovery"]
        assert result["evidence"]["bundle"]["heldout"]["rank"] == 4


def test_transport_rechecks_pairing_schedule_duplicate_prompts_and_unknown_time():
    clean = _fixture()
    for mutation in (
        "omit",
        "order",
        "late",
        "escape",
        "sum",
        "unknown",
        "equal",
        "overlap",
        "prompt",
        "heldout",
        "type",
        "excess",
        "diagnostic",
        "slot",
        "truncated",
    ):
        data = deepcopy(clean)
        row = data["tasks"][1]
        blocks = row["blocks"]
        records = blocks[0]["runs"]
        region = records[1]["regions"][0]
        if mutation == "omit":
            del records[2]
        if mutation == "order":
            blocks[0]["arm"] = "both"
        if mutation == "late":
            records[1]["first"][0] = 60
        if mutation == "escape":
            region["end"] = 999
        if mutation == "sum":
            region["gaps"] = 1
        if mutation == "unknown":
            region["work"] = {"barriers": 47}
        if mutation == "equal":
            row["lengths"][0] = 51
        if mutation == "overlap":
            records[3]["start"] = records[2]["end"]
        if mutation == "prompt":
            row["prompts"][0] = data["tasks"][0]["prompts"][0]
        if mutation == "heldout":
            row["split"] = "discovery"
        if mutation == "type":
            blocks[0]["cycle"] = False
        if mutation == "excess":
            records[0]["override"] = True
        if mutation == "diagnostic":
            records[0]["observed"] = True
        if mutation == "slot":
            region["slots"].reverse()
        if mutation == "truncated":
            blocks.pop()
        with pytest.raises(ValueError):
            _score(data)
    raw = encode(clean) + b"\n"
    corrupted = (
        raw[:-1],
        raw + b"\n",
        b'{"schema":"bad",' + raw[1:],
        b"[" * 5000,
        raw + b"{}",
        b"a" * (profile.LIMIT + 1),
    )
    for content in corrupted:
        with pytest.raises(ValueError):
            profile.restore(content, sha(content))


def test_profile_never_creates_state_or_calls_trainers(tmp_path, monkeypatch, capsys):
    from ironmule_product import cli

    def forbidden(*args, **kwargs):
        raise AssertionError("serving or training accessed")

    monkeypatch.setattr("ironmule_product.serving_policy.dream", forbidden)
    monkeypatch.setattr("ironmule_product.serving_policy.ServingLog.read", forbidden)
    data = _fixture()
    raw = encode(data) + b"\n"
    file = tmp_path / "profile.json"
    file.write_bytes(raw)
    root = tmp_path / "state"
    args = [
        "--state-dir",
        str(root),
        "--native-profile",
        str(file),
        "--sha256",
        sha(raw),
    ]
    assert cli.dream_cmd(args) == 0
    assert json.loads(capsys.readouterr().out) == {
        "input_sha256": sha(raw),
        "stored": False,
        **_score(data),
    }
    link = tmp_path / "alias"
    link.symlink_to(file)
    for bad in (
        args[:-2],
        [*args, "--through", "1"],
        [*args, "--previous", "x"],
        [*args, "--wave", "55,55"],
        [*args, "--capacity", "2"],
        [*args[:-1], "a" * 64],
        [*args[:3], str(link), *args[4:]],
    ):
        with pytest.raises(SystemExit) as failure:
            cli.dream_cmd(bad)
        assert failure.value.code == 2
    assert not root.exists()
