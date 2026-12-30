"""Falsify the inference rule on controlled synthetic histories."""

import base64

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_partition_effects as effects

gate = effects.gate


def _rows(which):
    cases = []
    for case, spec in gate.oracle.planned():
        singles = spec["pair"] not in spec["prefill"]
        split = len(spec["decode"]) > 1
        decision = which(singles, split)
        row = {
            "case": case,
            "spec": spec,
            "original": spec["role"] == "original",
            "focus": [235013, effects.RIVALS[int(decision)]],
            "answers": {"unseen": [0]},
            "ranked": [],
            "vectors": ["abc", "def"],
        }
        cases.append(row)
    return cases


def test_causal_rule_requires_the_whole_cross_and_an_unaffected_preparation():
    for formula, cause in (
        (lambda x, y: x, "prefill_pairing"),
        (lambda x, y: y, "decode_partition"),
        (lambda x, y: x and y, "unresolved"),
        (lambda x, y: False, "unresolved"),
    ):
        rows = _rows(formula)
        cells = effects.formation(rows)
        claim = effects.attribution(rows, cells)
        assert claim["local_cause"] == cause
        assert (
            claim["lower_level_mechanism"] == "unresolved"
            and not claim["independent_hardware"]
        )
        rows[13]["focus"][1] = 0
        assert effects.attribution(rows, cells)["local_cause"] == "unresolved"
    rows = _rows(lambda x, y: x)
    cells = effects.formation(rows)
    rows[1]["focus"][0] = 99
    assert effects.attribution(rows, cells)["local_cause"] == "unresolved"


def test_repetition_includes_all_sibling_outputs_and_preserves_every_control():
    for i in range(40):
        rows = _rows(lambda x, y: x)
        with pytest.raises(ValueError):
            effects.formation(rows[:i] + rows[i + 1 :])
        if i != 13:
            rows[i]["answers"]["unseen"][0] = 19
            with pytest.raises(ValueError):
                effects.formation(rows)


def test_nonfinite_or_wrong_float_buffers_never_rank_even_when_rehashed():
    np = pytest.importorskip("numpy")
    values = np.zeros(gate.VOCAB, dtype="<f4")
    values[34] = values[88] = 11.25
    clean = values.tobytes()
    saved = gate.vector(base64.b64encode(clean).decode(), sha(clean))
    rank = gate.rank(saved)
    assert (rank["first"], rank["second"], rank["gap"]) == (34, 88, 0.0)
    for value in (float("inf"), -float("inf"), float("nan")):
        values[77] = value
        raw = values.tobytes()
        with pytest.raises(ValueError):
            gate.vector(base64.b64encode(raw).decode(), sha(raw))
    raw = base64.b64encode(clean).decode()
    for changed in (raw[:-4], raw + "=", raw[:-4] + "AA?!", "0" + raw[1:]):
        with pytest.raises(ValueError):
            gate.vector(changed, sha(clean))
    values[77] = -0.0
    values[13845] = -1
    values[235013] = 2.5
    delta = effects.compare(saved, values)
    assert delta["unequal_bits"] == 3 and delta["unequal_values"] == 2
    assert delta["max_abs"] == 2.5 and delta["rival_margin_shift"] == 3.5
    assert delta["l2"] == pytest.approx(7.25**0.5)
