"""Rejection of a new SM86 identity by the unchanged prefix-v1 qualification."""

from copy import deepcopy

import pytest
from test_profile_prefix_watch import _cases, archive, split, study  # noqa: F401

from lab.portable_gpu import (
    paired_watch,
    profile_trial,
    profile_watch,
    profile_y_binding,
    profile_y_session,
)


@pytest.mark.parametrize("changed", ["build", "header", "both"])
def test_new_identity_must_never_take_credit_as_prefix_v1(split, changed):  # noqa: F811
    data = deepcopy(split[0])
    scope = data["scope"]
    record = scope["runtime"]["profile_mmq"]
    assert profile_watch.assigned(scope)
    assert paired_watch.judge(data)["status"] == "passed"
    profile_trial.validate(
        record, scope["hardware"], short=True, before=True, prefix=True
    )
    for view in (scope, data["champion"]):
        receipt = view["runtime"]["profile_mmq"]
        if changed != "header":
            receipt["build"] = profile_y_session.PIN
        if changed != "build":
            receipt["header"] = profile_y_binding.HEADER
    with pytest.raises(ValueError, match="unbound profile trial"):
        profile_trial.validate(
            record, scope["hardware"], short=True, before=True, prefix=True
        )
    with pytest.raises(ValueError, match="invalid .*MMQ"):
        profile_watch.assigned(scope)
    assert paired_watch.judge(data)["status"] == "invalid"
