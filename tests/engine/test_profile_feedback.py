"""Synthetic panels only. Check both launch orders, receipt reuse and the Dream journal."""

from __future__ import annotations

import json
import sqlite3

import pytest

from ironmule import experience
from ironmule._experience_store import DB
from lab.portable_gpu import profile_feedback as feedback


def panel():
    comparisons = {}
    for n in feedback.ROWS:
        cells = []
        for block in (0, 1, 2):
            for order in (["A", "B", "AA"], ["B", "A", "AA"]):
                for case in range(3):
                    cells.append(
                        {
                            "rows": n,
                            "block": block,
                            "order": order.copy(),
                            "case": case,
                            "A": 12.0,
                            "AA": 8.0,
                            "B": 6.0,
                            "gain": 0.25,
                        }
                    )
        comparisons[n] = {"fixed-k": cells}
    return {
        "build": feedback.profile_trial.PREFIX_BUILD,
        "receipt": "a" * 64,
        "hardware": {"device_sha256": "b" * 64},
        "serving_authorized": False,
        "g2": False,
        "isolated_pick": None,
        "comparisons": comparisons,
    }


def change(proof, rows, position, us):
    cell = proof["comparisons"][rows]["fixed-k"][position]
    cell.update(B=us, gain=1 - us / min(cell["A"], cell["AA"]))


def test_unequal_controls_ties_and_reversed_counterparts():
    proof = panel()
    change(proof, 29, 4, 10.0)
    change(proof, 29, 17, 8.0)
    change(proof, 29, 1, 4.0)
    change(proof, 35, 3, 16.0)
    data = feedback._diagnose(proof["comparisons"])
    assert data["next_investigation"] == "compare-launch-orders"
    assert (data["cells"], data["losses"], data["ties"]) == (198, 2, 1)
    first, second = data["targets"]
    assert (first["rows"], first["blocks"], second["rows"]) == (29, 2, 35)
    assert first["failures"] == [
        {
            "block": 0,
            "case": 1,
            "order": ["B", "A", "AA"],
            "gain": -0.25,
            "reversed_order_gain": 0.5,
        },
        {
            "block": 2,
            "case": 2,
            "order": ["B", "A", "AA"],
            "gain": 0.0,
            "reversed_order_gain": 0.25,
        },
    ]
    change(proof, 29, 7, 9.0)
    assert (
        feedback._diagnose(proof["comparisons"])["next_investigation"]
        == "repeat-same-case"
    )


@pytest.mark.parametrize(
    "flaw",
    [
        "shape",
        "duplicate",
        "case",
        "control",
        "order",
        "nan",
        "zero",
        "gain",
        "label",
        "all-win",
    ],
)
def test_damage_or_non_veto_cannot_produce_a_queue(flaw):
    proof = panel()
    if flaw != "all-win":
        change(proof, 29, 1, 8.0)
    data = proof["comparisons"]
    row = data[52]["fixed-k"][0]
    if flaw == "shape":
        del data[60]
    elif flaw == "duplicate":
        data[52]["fixed-k"][1] = row.copy()
    elif flaw == "case":
        row["case"] = False
    elif flaw == "control":
        row["AA"] = 13.0
    elif flaw == "order":
        row["order"].reverse()
    elif flaw == "nan":
        row["B"] = float("nan")
    elif flaw == "zero":
        row["A"] = 0
    elif flaw == "gain":
        row["gain"] = True
    elif flaw == "label":
        row["rows"] = 29
    with pytest.raises(ValueError):
        feedback._diagnose(data)


def test_diagnostic_journal_is_bound_to_all_cells_and_device(tmp_path):
    proof = panel()
    change(proof, 60, 13, 9.0)

    def read(restart=True):
        return feedback._remember(tmp_path, proof, restart=restart)

    with pytest.raises(ValueError, match="missing journal"):
        read()
    report = read(False)
    assert report["next_investigation"] == "isolate-failed-cells"
    assert report["serving_authorized"] is report["g2"] is False
    assert report["qualification_required"] is True
    assert read() == read(False) == report
    mem = experience.Memory(tmp_path / "offline-j8-feedback")
    (record,) = mem.entries()
    cells = json.loads(mem.read_artifact(record["id"], "comparisons.json"))
    assert cells == [proof["comparisons"][n]["fixed-k"] for n in feedback.ROWS]
    proof["hardware"]["device_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="missing or foreign"):
        read()
    proof["hardware"]["device_sha256"] = "b" * 64
    change(proof, 26, 2, 5.0)
    with pytest.raises(ValueError, match="checkpoint drift"):
        read()
    change(proof, 26, 2, 6.0)
    foreign = tmp_path / "foreign"
    imported = experience.Memory(foreign / "offline-j8-feedback")
    imported.import_file(mem.export(tmp_path / "evidence.zip"))
    with pytest.raises(ValueError, match="missing or foreign"):
        feedback._remember(foreign, proof, restart=True)
    backup = mem.backup(tmp_path / "backup.zip")
    with sqlite3.connect(mem.root / DB) as db:
        db.execute("UPDATE blobs SET data = ?", (b"damaged",))
    with pytest.raises(ValueError):
        read()
    mem.restore(backup)
    assert read() == report


def test_replay_rechecks_raw_before_reading_any_memory(tmp_path, monkeypatch):
    proof = panel()
    change(proof, 52, 1, 10.0)
    archive = tmp_path / "receipt.zip"
    raw = []
    trial = feedback.profile_trial
    monkeypatch.setattr(trial, "prefix_sources", lambda: raw.append("sources"))

    def verify(path, digest, root, *, spec_digest):
        assert (path, digest, root, spec_digest) == (
            archive,
            "a" * 64,
            tmp_path,
            trial.PREFIX_BUILD,
        )
        raw.append("verify")
        return proof

    monkeypatch.setattr(feedback.profile_repeat, "verify", verify)
    monkeypatch.setattr(
        trial, "nominate", lambda data, *, prefix: None if prefix else "fixed-k"
    )
    args = archive, "a" * 64, tmp_path, tmp_path
    feedback.replay(*args)
    assert not feedback.replay(*args, restart=True)["serving_authorized"]
    assert raw == ["sources", "verify"] * 2
    for field, value in (
        ("build", "c" * 64),
        ("receipt", "d" * 64),
        ("g2", True),
        ("isolated_pick", "fixed-k"),
        ("serving_authorized", 1),
    ):
        prior = proof[field]
        proof[field] = value
        with pytest.raises(ValueError):
            feedback.replay(*args, restart=True)
        proof[field] = prior
    monkeypatch.setattr(trial, "nominate", lambda *a, **kw: "fixed-k")
    with pytest.raises(ValueError, match="verified prefix veto"):
        feedback.replay(*args, restart=True)


def test_reject_ordinary_ten_length_build_before_considering_any_input(tmp_path):
    with pytest.raises(ValueError, match="prefix build"):
        feedback.replay(tmp_path / "absent.zip", "a" * 64, tmp_path, tmp_path)
    assert not (tmp_path / "offline-j8-feedback").exists()
