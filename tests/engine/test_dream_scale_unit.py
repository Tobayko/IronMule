"""Disallow the original collision and cross-wiring with unchanged call counts."""

import pytest

from lab.portable_gpu import dream_scale_unit as unit


def test_each_template_and_both_phase_calls_stay_with_their_own_entry():
    pieces = []
    for a in unit.arms():
        (_, send, _), (_, fold, _) = unit.helpers(a)
        entry = unit.symbol(a)
        pieces.append(
            f"void {send}() {{}} void {fold}() {{ {send}<0>(); {send}<1>(); }} "
            f"void {entry}() {{ {fold}<4>(); }} {entry}();"
        )
    all_eight = "\n".join(pieces)
    old = unit.normalize(all_eight)
    assert old.count("void im_send631_7(") == old.count("void im_fold631_7(") == 8
    for damaged in (
        old,
        all_eight + pieces[0],
        all_eight.replace("im_send794_1", "im_send794_0"),
        all_eight.replace("im_send794_3<0>", "im_send794_3"),
        all_eight.replace("im_fold794_7<", "temp<")
        .replace("im_fold794_0<", "im_fold794_7<")
        .replace("temp<", "im_fold794_0<"),
        all_eight.replace("im_scale665_4", "im_scale665_5"),
    ):
        with pytest.raises(ValueError):
            unit.normalize(damaged)
    # Even correct template wiring alone cannot qualify a different unit.
    with pytest.raises(ValueError, match="changed scale computation"):
        unit.check_unit(all_eight)
    with pytest.raises(ValueError):
        list(unit.helpers(True))
