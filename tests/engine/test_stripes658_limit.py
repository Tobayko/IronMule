"""Synthetic control-flow tests, independent of any compiled image or run."""

import pytest

from lab.portable_gpu import dream_stripes658_limit as model


def test_relocation_keeps_independent_path_charges_and_traps():
    # Build small forward-only entry and tail graphs. Offsets vary identically
    # to a moved page, independently of any CUDA assembler or archive.
    def code(stop):
        same = ("", "IADD3", ["RZ"])
        rows = [same] * 112
        for pc, entry in model.old.DISPATCH.items():
            dest = {
                12: 37,
                17: 36,
                21: 39,
                25: 31,
                29: 39,
                30: 35,
                34: 39,
                40: stop,
            }.get(pc)
            rows[pc] = (
                *entry,
                (["P1"] if pc in (29, 34) else []) + [hex(16 * dest) if dest else ""],
            )
        rows[35] = rows[36] = ("", "BPT.TRAP", ["0x1"])
        fold = stop + 16
        rows[stop + 1] = ("@!P1", "BRA", ["P2", hex(fold * 16)])
        loops = {}
        end = fold + 16
        for mode, origin, exit_at in (
            ("pair", 41, stop),
            ("single", stop, fold),
            ("fold", fold, end),
        ):
            a = origin + 4
            b = a + 5
            rows[b - 1] = ("@P0", "CALL.REL.NOINC", [hex((b + 1) * 16)])
            rows[b] = ("", "BRA", [hex(a * 16)])
            rows[exit_at - 1] = ("", "EXIT", [""])
            loops[mode] = {"start": a, "end": b, "sites": 6}
        rows[end] = ("", "BRA", [hex(end * 16)])
        for k in range(end + 1, len(rows)):
            rows[k] = ("", "NOP", [""])
        return rows, loops

    controls = []
    for stop in (55, 61):
        program, loops = code(stop)
        result = model.measure(program, loops)
        assert result["other"] == stop and result["fold"] == stop + 16
        assert result["costs"]["fold"]["setup"] == 6
        controls.append(result["costs"])
        for pc in (8, 12, 17, 21, 25, 29, 30, 34, 40):
            rows = program[:]
            rows[pc] = ("", "NOP", [""])
            with pytest.raises(ValueError):
                model._entry(rows, stop)
        for fault in (stop - 1, stop + 1, stop + 15, stop + 31, stop + 32):
            rows = program[:]
            rows[fault] = ("", "BPT.TRAP", ["0x1"])
            with pytest.raises(ValueError):
                model.measure(rows, loops)
    assert controls[0]["single"] == controls[1]["single"]
    assert controls[0]["fold"] == controls[1]["fold"]
    assert controls[0]["pair"]["max_path"] + 6 == controls[1]["pair"]["max_path"]


def test_late_labels_and_layout_aliases_cannot_count_as_success():
    fixed = {
        "registers": 119,
        "code": "same",
        "inherited": {k: {"sites": 17} for k in model.MODES},
    }
    records = {k: fixed for k in model.KEYS}
    summary = model.feedback(records, [])
    assert len(summary["contrasts"]) == 36
    assert all(r["binary_alias"] and r["sites"] == 0 for r in summary["contrasts"])
    assert not summary["shorter"] and summary["winner"] is None
    assert not any(
        summary[k]
        for k in (
            "pressure_forecast",
            "depth_forecast",
            "ranking_confirmed",
            "eligible",
            "service",
            "grant",
            "device",
        )
    )
    with pytest.raises(ValueError):
        model.feedback(dict(list(records.items())[:-1]), [])
