"""Exercise true phase boundaries and attempt to borrow other phase labels."""

import json

import pytest

from lab.portable_gpu import dream_scale_phase_audit as audit


def test_recover_uniform_evidence_and_reject_swapped_late_phase():
    from lab.portable_gpu import dream_scale_feedback as feedback

    observation = json.loads(feedback.DATA.read_bytes())
    for k, item in observation["panels"].items():
        rows, panel = feedback.disassembly(item, observation["control"])
        result = audit.compare(rows, panel, (int(k),) * 6)
        assert not result["faults"] and result["proofs"] == item["wiring"]
        for phase in range(6):
            masks = [int(k)] * 6
            masks[phase] ^= (1, 2, 4)[phase % 3]
            wrong = audit.compare(rows, panel, tuple(masks))
            assert list(wrong["faults"]) == [feedback.MODES[phase // 2]]
            assert not wrong["eligible"]


def test_source_experiment_and_inactive_controls_are_factor_matched():
    from lab.portable_gpu import dream_scale_phases as study

    cells = [a.masks for a in study.arms()]
    off, both, late, early, other, alone, raw, byte = cells
    assert len(set(cells)) == 8
    assert off == (0,) * 6
    assert both == (5, 5, 2, 2, 1, 1)
    assert late == (0, 5) + other[2:] and early == (5, 0) + other[2:]
    assert other[:2] == (0, 0) and alone == late[:2] + off[2:]
    assert raw == (0, 4) + other[2:] and byte == (0, 1) + other[2:]
    assert len({study.block(k) for k in range(8)}) == 8
    assert not set("045").intersection(study.ORDER)
    with pytest.raises(ValueError):
        study.Variant(True)
    with pytest.raises(ValueError):
        study.changes(study.Variant(2), study.block(0) * 6)
