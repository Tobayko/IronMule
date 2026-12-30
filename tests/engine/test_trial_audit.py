"""Portable structural replays must never open the user's serving state."""

import json
from copy import deepcopy

import pytest

from ironmule import trial_audit as audit
from ironmule._experience_store import encode, sha
from ironmule_product import cli


def table():
    data = {
        "schema": audit.SCHEMA,
        "source": sha(b"archive"),
        "target": sha(b"tool"),
        "domain": sha(b"domain"),
        "setup_ns": 18,
        "slot_ns": 23,
        "charge": "inspect",
        "features": 2,
        "criteria": 2,
        "scale": 8,
        "groups": [],
    }
    previous = data["source"]
    for i in range(3):
        labels = []
        for j in range(3):
            lower = j == 2 and i != 1
            shape = sha(encode(["source", i, j]))
            features = [1, j / 2]
            response = [
                [shape, sha(encode(j)), features],
                data["domain"],
                sha(encode([i, j])),
                [0 if lower else -0.25, 0],
                0.25 if lower else 0,
                lower,
                10 + j,
            ]
            labels.append(response)
        panels = [[str(i), 17, labels]]
        data["groups"].append(
            {
                "parent": previous,
                "panels": panels,
                "id": sha(encode([previous, panels])),
            }
        )
        previous = data["groups"][-1]["id"]
    return data


def parsed(doc):
    payload = encode(doc) + b"\n"
    return audit.report(payload, sha(payload))


def seal(doc):
    prev = doc["source"]
    for row in doc["groups"]:
        row["parent"] = prev
        prev = sha(encode([prev, row["panels"]]))
        row["id"] = prev
    return doc


def test_resealed_repeats_wrong_domains_invalid_gain_and_unsupported_cost():
    result = parsed(table())
    assert (
        result["warmup"] == 3
        and result["evaluated"] == 6
        and result["panels_with_hits"] == 1
    )
    assert result["comparison"]["grid"]["ns_including_misses"] == 100
    assert result["comparison"]["uniform"]["attempts_if_hit"] == pytest.approx(2)
    assert result["comparison"]["uniform"]["ns_to_first_if_hit"] == pytest.approx(39.5)
    assert (
        result["next"] == "pause"
        and result["production_training_labels"] == 0
        and result["ttft"] is None
    )
    for key in (
        "launch_authorized",
        "adopt",
        "device_execution",
        "service_qualification",
        "g2",
    ):
        assert not result[key]
    template = table()
    for where, value in (
        (0, template["groups"][0]["panels"][0][2][0][0]),
        (1, sha(b"foreign")),
        (2, sha(encode([0, 2]))),
        (3, [-0.1, 0]),
        (4, -0.01),
        (5, 1),
        (6, True),
        (6, 24),
    ):
        doc = deepcopy(template)
        doc["groups"][-1]["panels"][0][2][2][where] = value
        with pytest.raises(ValueError):
            parsed(seal(doc))
    doc = deepcopy(template)
    doc["groups"].reverse()
    with pytest.raises(ValueError):
        parsed(doc)
    with pytest.raises(ValueError):
        parsed(template | {"grant": True})


def test_cli_has_no_write_path_even_on_malformed_or_oversized_input(tmp_path, capsys):
    path = tmp_path / "replay"
    state = tmp_path / "never_create"
    body = encode(table()) + b"\n"
    path.write_bytes(body)
    args = [
        "--state-dir",
        str(state),
        "--search-audit",
        str(path),
        "--sha256",
        sha(body),
    ]
    assert cli.dream_cmd(args) == 0
    assert json.loads(capsys.readouterr().out) == {
        "input_sha256": sha(body),
        "stored": False,
        **parsed(table()),
    }
    for prompt in [
        args[:-2],
        args[:-1] + ["4" * 64],
        args + ["--previous", "a" * 64],
        args + ["--through", "1"],
        args + ["--capacity", "2"],
        args + ["--wave", "7,9"],
    ]:
        with pytest.raises(SystemExit) as e:
            cli.dream_cmd(prompt)
        assert e.value.code == 2
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(SystemExit):
        cli.dream_cmd([str(link) if t == str(path) else t for t in args])
    for wire in (
        body.rstrip(),
        body[:10],
        b"\xff",
        b'["x",' + b"[" * 2000 + b"1" + b"]" * 2000 + b"]",
        body + b" " * (audit.LIMIT + 1),
    ):
        path.write_bytes(wire)
        with pytest.raises(SystemExit) as e:
            cli.dream_cmd(args[:-1] + [sha(wire)])
        assert e.value.code == 2 and not state.exists()
