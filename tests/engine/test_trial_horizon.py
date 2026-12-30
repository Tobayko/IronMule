"""The offline horizon must count failed units without changing serving state."""

import json

import pytest

from ironmule import trial_audit, trial_horizon
from ironmule._experience_store import encode, sha
from ironmule_product import cli


def receipt(*, late=500_000):
    domain = sha(b"compiler-only")
    data = {
        "schema": trial_audit.SCHEMA,
        "source": sha(b"input"),
        "target": sha(b"build"),
        "domain": domain,
        "charge": "inspect",
        "setup_ns": 1_100_000,
        "slot_ns": 2_000_000,
        "features": 2,
        "criteria": 1,
        "scale": 1,
        "groups": [],
    }
    parent = data["source"]
    for i in range(3):
        rows = []
        for j in range(2):
            passed = i == 1 and j == 1
            shape = sha(encode(["source", i, j]))
            rows.append(
                [
                    [shape, sha(encode(j)), [1, j]],
                    domain,
                    sha(encode([i, j])),
                    [0],
                    int(passed),
                    passed,
                    late if j else 1_000_000,
                ]
            )
        panels = [[str(i), 1_000_333, rows]]
        root = sha(encode([parent, panels]))
        data["groups"].append({"id": root, "parent": parent, "panels": panels})
        parent = root
    return encode(data) + b"\n"


def test_full_slot_reserved_including_invisible_and_variable_last_price():
    raw = receipt()
    delayed = receipt(late=1_950_000)

    def grid(data, ms):
        return trial_horizon.report(data, sha(data), ms)["comparison"]["grid"]

    assert grid(raw, 2) == grid(delayed, 2)
    assert grid(raw, 2)["expected_hits"] == 0 and grid(raw, 2)["attempts"] == 2
    assert grid(raw, 2)["ns_per_hit"] is None
    assert grid(raw, 3)["expected_hits"] == 1 and grid(raw, 3)["attempts"] == 4
    assert (
        grid(raw, 3)["mean_first_ns"] == 2_500_333
        and grid(raw, 3)["ns_per_hit"] == 5_000_666
    )
    assert grid(delayed, 3)["mean_first_ns"] == 3_950_333
    assert grid(raw, 0)["elapsed_ns"] == 2_000_666 and grid(raw, 0)["attempts"] == 0
    for value in (False, -1, 2.1, 2**61):
        with pytest.raises(ValueError):
            grid(raw, value)


def test_timed_cli_never_touches_production_even_if_options_or_records_are_invalid(
    tmp_path, capsys
):
    path = tmp_path / "history"
    store = tmp_path / "do-not-open"
    data = receipt()
    path.write_bytes(data)
    common = ["--state-dir", str(store), "--search-ms", "3"]
    args = common + ["--search-audit", str(path), "--sha256", sha(data)]
    assert cli.dream_cmd(args) == 0
    output = json.loads(capsys.readouterr().out)
    assert output == dict(
        input_sha256=sha(data), stored=False, **trial_horizon.report(data, sha(data), 3)
    )
    assert output["next"] == "pause" and not output["g2"] and not output["adopt"]
    for case in (
        common,
        args[:-2],
        args[:-1] + ["0" * 64],
        args + ["--previous", "0" * 64],
        args + ["--wave", "3,4"],
        args + ["--through", "1"],
        args + ["--capacity", "2"],
        args + ["--search-ms", "-1"],
    ):
        with pytest.raises(SystemExit) as error:
            cli.dream_cmd(case)
        assert error.value.code == 2
    for bad in (
        data[:-1],
        data + b"x",
        data.replace(b'"setup_ns"', b'"unexpected"'),
        b"[" * 5000,
    ):
        path.write_bytes(bad)
        with pytest.raises(SystemExit) as error:
            cli.dream_cmd(args[:-1] + [sha(bad)])
        assert error.value.code == 2
    assert not store.exists()
