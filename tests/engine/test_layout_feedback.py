"""Use paired HTTP evidence to change generated code. Timings are synthetic."""
import copy

import pytest
from test_layout_generation import routes
from test_ttft_continuation import PARENT, _search, _setup

from ironmule import (
    evolution,
    expert_layout,
    layout_codegen,
    layout_policy,
    ttft_feedback,
)
from ironmule._experience_store import encode, sha


def _branch():
    champion, history = _setup(queued=True)
    champion["runtime"]["layout_feedback"] = layout_policy.FEEDBACK
    return champion, history


def _veto(champion, bits=(0, 1, 4)):
    context = ttft_feedback.binding(PARENT, sha(encode(champion)), layout_policy.PROTOCOL,
                                    layout_codegen.digest(bits))
    empty = [0.] * ttft_feedback.SIZE
    orders = [empty.copy(), empty.copy()]
    orders[0][3], orders[1][3] = -.03, -.02
    return {"status": "veto", "champion": PARENT, "active": PARENT, "strategy": sha(encode(bits)),
            "feedback": {"context": context, "probe": empty, "specialized": empty, "orders": orders}}


def _pick(champion, history):
    return layout_policy.select(routes(), PARENT, champion=champion, history=history)["bits"]


def test_repeated_loss_changes_executable_code_and_binds_screen_to_evidence():
    champion, history = _branch()
    assert _pick(champion, history) == [0, 1, 4]
    history.append(_veto(champion))
    new = _pick(champion, history)
    assert new == [0, 1, 5]
    assert expert_layout.device_check(tuple(new)) != expert_layout.device_check((0, 1, 4))
    screen, winner = _search(champion, history)
    assert screen["layout"]["bits"] == winner["layout"]["bits"] == new
    assert screen["feedback"]["trials"] == 0  # residuals from the old kernel do not transfer
    assert screen["baseline"]["layout"]["bits"] == [0, 1, 4]
    revised = copy.deepcopy(history)
    revised[-1]["feedback"]["orders"][1][3] = 0.
    with pytest.raises(ValueError):
        evolution.validate_screen(screen, winner, champion, history=revised)
    history.append(_veto(champion, tuple(new)))
    assert _pick(champion, history) not in ([0, 1, 4], new)


@pytest.mark.parametrize("case", ["one_order", "different_load", "tail", "tps", "small",
                                  "worker", "other_parent", "rollback", "error", "legacy"])
def test_unconfirmed_or_out_of_scope_losses_do_not_exclude_a_kernel(case):
    champion, history = _branch()
    loss = _veto(champion)
    history.append(loss)
    first, second = loss["feedback"]["orders"]
    if case == "one_order":
        second[3] = 0.
    elif case == "different_load":
        second[6], second[3] = second[3], 0.
    elif case in ("tail", "tps"):
        for order in (first, second):
            order[4 if case == "tail" else 5], order[3] = order[3], 0.
    elif case == "small":
        first[3] = -.009
    elif case == "worker":
        champion["binary"]["libggml-cuda.so"] = "e"*64
    elif case == "other_parent":
        loss["champion"] = "f"*64
    elif case == "rollback":
        history.append({"status": "revoked", "active": PARENT})
    elif case == "error":
        loss["status"] = "error"
    else:
        del champion["runtime"]["layout_feedback"]
    assert _pick(champion, history) == [0, 1, 4]


def test_alternate_keeps_holdout_and_strict_validation(monkeypatch):
    champion, history = _branch()
    history.append(_veto(champion))
    with pytest.raises(ValueError, match="history"):
        _pick(champion, [])
    broken = copy.deepcopy(history)
    broken[-1]["feedback"]["orders"][0][3] = False
    with pytest.raises(ValueError, match="vector"):
        _pick(champion, broken)
    original = expert_layout._cost
    heldout = []

    def failed_holdout(data, bits):
        if len(data) == 3 and bits is not None:
            heldout.append(bits)
            return original(data, None)
        return original(data, bits)

    monkeypatch.setattr(expert_layout, "_cost", failed_holdout)
    with pytest.raises(ValueError, match="both routing partitions"):
        _pick(champion, history)
    assert heldout == [(0, 1, 5)]
