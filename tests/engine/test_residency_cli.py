"""The fixed-layout counterfactual is read-only and cannot hide other replay flags."""

import json

import pytest

from ironmule import expert_profile, expert_residency
from ironmule._experience_store import encode, sha
from ironmule_product import cli


def test_select_requires_two_independent_partitions_and_a_capacity(tmp_path, capsys):
    items = []
    for i, role in enumerate(("discovery", "discovery", "check")):
        row = [0] * 256
        row[i : 8 + i] = [10] * 8
        items.append(
            {
                "split": role,
                "input": sha(encode(i)),
                "repeat": 0,
                "lengths": [5, 5],
                "layers": [row],
                "width": 8,
            }
        )
    body = (
        encode(
            {
                "schema": expert_profile.SCHEMA,
                "source": sha(b"counterfactual"),
                "observations": items,
            }
        )
        + b"\n"
    )
    data = tmp_path / "graphs.json"
    data.write_bytes(body)
    state = tmp_path / "absent"
    head = ["--state-dir", str(state)]
    tail = ["--expert-profile", str(data), "--sha256", sha(body)]
    args = [*head, *tail, "--resident-pairs", "8"]
    assert cli.dream_cmd(args) == 0
    reply = json.loads(capsys.readouterr().out)
    expected = expert_residency.report(body, sha(body), 8)
    assert encode(reply) == encode(expected | {"stored": False})
    for other in (
        [*head, "--resident-pairs", "8"],
        [*head, "--resident-pairs", "8", "--expert-profile", str(data)],
        [
            *head,
            "--resident-pairs",
            "8",
            "--search-audit",
            str(data),
            "--sha256",
            sha(body),
        ],
        [*args, "--through", "1"],
        [*args, "--search-ms", "3000"],
        [*args, "--wave", "7,9"],
        [*args, "--lag-ms", "0"],
        [*args, "--previous", sha(body)],
        [*args[:-1], "0"],
        [*args[:-1], "257"],
        [sha(b"other") if t == sha(body) else t for t in args],
    ):
        with pytest.raises(SystemExit) as e:
            cli.dream_cmd(other)
        assert e.value.code == 2
        assert not capsys.readouterr().out
    assert list(tmp_path.iterdir()) == [data] and data.read_bytes() == body
    link = tmp_path / "link"
    link.symlink_to(data)
    with pytest.raises(SystemExit):
        cli.dream_cmd([str(link) if t == str(data) else t for t in args])
    assert not state.exists()
