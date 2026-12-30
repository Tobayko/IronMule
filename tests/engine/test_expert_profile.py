"""An expert profile advises the operator. It cannot change the active plan."""

import json
from copy import deepcopy

import pytest

from ironmule import expert_profile as study
from ironmule._experience_store import encode, sha
from ironmule_product import cli


def _case(label, split, counts, width=8):
    return {
        "input": sha(label.encode()),
        "repeat": 0,
        "split": split,
        "lengths": [sum(counts) // 8],
        "width": width,
        "layers": [counts],
    }


def _sample():
    return {
        "schema": study.SCHEMA,
        "source": sha(b"archive"),
        "observations": [
            _case("train", "discovery", [16] * 8 + [0] * 248),
            _case("weak", "check", [1] * 256),
            _case("wide", "check", [300] * 8 + [0] * 248, 16),
        ],
    }


def _replay(doc):
    data = encode(doc) + b"\n"
    return study.report(data, sha(data))


def test_unseen_loss_cannot_reselect_or_hide_a_wide_call():
    doc = _sample()
    full = _replay(doc)
    del doc["observations"][1:]
    initial = _replay(doc)
    assert full["choice"] == initial["choice"] == "even_2_1"
    assert initial["next"] == "needs_checks"
    assert full["comparisons"] == initial["comparisons"]
    assert full["check_losses"] == 1 and full["next"] == "investigate_regression"
    assert (
        full["unchanged_widths"] == 1
        and full["observations"][-1]["saved_bytes"] is None
    )
    assert not any(
        full[k]
        for k in (
            "adopt",
            "launch_authorized",
            "g2",
            "training_labels",
            "device_execution",
        )
    )


def test_reject_overlap_changed_scope_missing_repeat_and_corrupt_counts():
    for change in (
        lambda a: a[1].update(input=a[0]["input"]),
        lambda a: a[1].update(layers=a[0]["layers"], lengths=a[0]["lengths"]),
        lambda a: a[1].update(repeat=1),
        lambda a: a[0].update(width=16),
        lambda a: a[0].update(lengths=[True, 15]),
        lambda a: a[0].update(layers=[[True] * 256]),
        lambda a: a[0].update(layers=[[1] * 256]),
        lambda a: a[0].update(adopt=True),
        lambda a: a.extend([deepcopy(a[0])]),
    ):
        panel = _sample()
        change(panel["observations"])
        with pytest.raises(ValueError):
            _replay(panel)
    valid = encode(_sample()) + b"\n"
    for blob in (
        valid[:-1],
        valid + b"\n",
        b'{"schema":"earlier",' + valid[1:],
        b"[" * 5000 + b"]" * 5000,
    ):
        with pytest.raises(ValueError):
            study.report(blob, sha(blob))
    with pytest.raises(ValueError):
        study.report(valid, sha(b"stale"))


def test_cli_runs_read_only_and_refuses_a_truncated_or_aliased_study(tmp_path, capsys):
    path = tmp_path / "case.json"
    state = tmp_path / "production"
    data = encode(_sample()) + b"\n"
    path.write_bytes(data)
    args = [
        "--state-dir",
        str(state),
        "--expert-profile",
        str(path),
        "--sha256",
        sha(data),
    ]
    assert cli.dream_cmd(args) == 0
    reply = json.loads(capsys.readouterr().out)
    assert reply == {"stored": False, "input_sha256": sha(data), **_replay(_sample())}
    for extra in (
        ["--previous", sha(data)],
        ["--through", "1"],
        ["--wave", "3,2"],
        ["--lag-ms", "0"],
    ):
        with pytest.raises(SystemExit) as e:
            cli.dream_cmd([*args, *extra])
        assert e.value.code == 2
    link = tmp_path / "alias.json"
    link.symlink_to(path)
    with pytest.raises(SystemExit):
        cli.dream_cmd([str(link) if t == str(path) else t for t in args])
    path.write_bytes(data[:-1])
    with pytest.raises(SystemExit):
        cli.dream_cmd(args)
    assert not state.exists()
