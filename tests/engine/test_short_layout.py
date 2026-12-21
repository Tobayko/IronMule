"""Generated J8 and J16 code, real CPU admission loop, synthetic counters and history."""

from copy import deepcopy
from itertools import product

import pytest
from test_burst_counterprobe import _setup_parent
from test_layout_codegen import _stock, original, tree  # noqa: F401
from test_layout_generation import routes
from test_mixed_policy import _sample
from test_mixed_probe import worker  # noqa: F401
from test_wave_policy import BINARY, PARENT

from ironmule import (
    evolution,
    expert_layout,
    layout_codegen,
    layout_policy,
    mixed_policy,
    ttft_feedback,
    ttft_policy,
)
from ironmule._experience_store import encode, sha
from ironmule_product import ggml_bridge
from lab.portable_gpu import layout_lab, strategy_probe


def _setup():
    champion, history = _setup_parent()
    runtime = champion["runtime"]
    runtime.pop("burst_counterprobe")
    runtime.update(
        mixed_cuda=layout_policy.SHORT_CUDA,
        mixed_lead=mixed_policy.DEEP,
        layout_feedback=layout_policy.FEEDBACK,
    )
    return champion, history


def _layout(champion, history):
    return layout_policy.select(routes(), PARENT, champion=champion, history=history)


def test_dual_pins_are_disjoint_and_cancel_cleanly(original, tree):  # noqa: F811
    headers, _ = original
    stock = headers[layout_lab.TARGET]
    grammar = set(product(expert_layout.GRAMMAR, layout_codegen.SHORT_GRAMMAR))
    assert set(layout_codegen.SHORT_DIGESTS) == grammar
    known = set(layout_codegen.DIGESTS.values())
    for long, short in grammar:
        body = layout_codegen.generate(stock, long, short_bits=short)
        assert sha(body) == layout_codegen.digest(long, short_bits=short)
        assert sha(body) not in known
        known.add(sha(body))
        for symbol in (b"im_layout_launches", b"im_short_mmq_launches"):
            assert body.count(b"atomicAdd(&" + symbol) == 1
        assert body.count(b"args.ncols_dst > 128 && args.ncols_dst <= 1024") == 1
    assert len(known) == 80
    with (
        pytest.raises(InterruptedError),
        layout_codegen.specialize(tree, headers, long, short_bits=short) as pin,
    ):
        unit = tree / layout_codegen.TARGET
        assert pin.encode() in unit.read_bytes()
        assert (unit.parent / "ironmule-q4/mmq.cuh").read_bytes() == body
        raise InterruptedError
    _stock(tree, original)


def _veto(champion, layout, *, mixed, regular=0):
    identity = sha(encode(champion))
    scope = sha(
        encode([ttft_feedback.PANELS, PARENT, identity, layout_policy.PROTOCOL])
    )
    feedback = {
        "context": ttft_feedback.binding(
            PARENT, identity, layout_policy.PROTOCOL, layout["sha256"]
        ),
        "orders": [[regular] * 12 for _ in range(2)],
        "probe": [0] * 12,
        "specialized": [0] * 12,
        "panels": {"scope": scope, "mixed": mixed, "direct": [0] * 10, "burst": 0},
    }
    return {
        "status": "veto",
        "active": PARENT,
        "champion": PARENT,
        "feedback": feedback,
        "strategy": sha(encode(layout)),
    }


def test_local_veto_affects_only_matching_branch_and_metric():
    champion, history = _setup()
    old = _layout(champion, history)
    one = _veto(champion, old, mixed=[[-0.1, 0], [0, -0.2]])
    assert _layout(champion, history + [one]) == old
    both = _veto(champion, old, mixed=[[0, -0.1], [0, -0.2]])
    new = _layout(champion, history + [both])
    assert old["bits"] == new["bits"] and old["short_bits"] != new["short_bits"]
    assert _layout(champion, history + [both, history[0]]) == old
    slow = _veto(champion, old, mixed=[[0, 0], [0, 0]], regular=-0.1)
    changed = _layout(champion, history + [slow])
    assert changed["bits"] != old["bits"] and changed["short_bits"] == old["short_bits"]
    for _ in range(3):
        current = _layout(champion, history)
        history.append(_veto(champion, current, mixed=[[-0.1, 0], [-0.2, 0]]))
    with pytest.raises(layout_policy.LayoutUnavailable, match="short"):
        _layout(champion, history)
    history[-1]["feedback"]["panels"]["mixed"][1][0] = float("nan")
    with pytest.raises(ValueError, match="panel"):
        _layout(champion, history)


def test_replay_rejects_lost_mixed_dispatch_or_changed_specialization():
    champion, history = _setup()
    s = ttft_policy.start(
        champion,
        [],
        protocol=layout_policy.PROTOCOL,
        routes=routes(),
        parent=PARENT,
        active=PARENT,
        history=history,
        screen_binary=BINARY,
    )
    while (plan := evolution.next_plan(s)) is not None:
        assert len(s["rows"]) < 30 and len(encode(plan)) <= 512
        sample = _sample(
            plan,
            BINARY if "layout" in plan else champion["binary"],
            {2: 100.0, 3: 180.0, 4: 170.0},
        )
        panel = sample["mixed"]
        panel.update(split_digests=["a" * 64, "b" * 64])
        if "lead" in plan:
            panel["leads"] = [1, 1]
        if "layout" in plan:
            count = 39 * {2: 10, 3: 7, 4: 6}[plan.get("short", 2)]
            sample["execution"]["short_calls"] = [0] * 8 + [count, count]
            batches = (
                (11, 11)
                if "lead" in plan
                else {2: (11, 12), 3: (9, 9), 4: (7, 9)}[plan.get("short", 2)]
            )
            panel["short_calls"] = [39 * n for n in batches]
        s["rows"].append({"plan": plan, "sample": sample})
    choice = evolution.winner(s)
    assert choice and "short_bits" in choice["layout"]
    evolution.validate_screen(s, choice, champion, history=history)
    for section, index, value in (
        ("execution", 1, 39),
        ("execution", 8, 0),
        ("execution", 9, True),
        ("mixed", 0, 0),
        ("mixed", 1, 10**12),
    ):
        bad = deepcopy(s)
        bad["rows"][1]["sample"][section]["short_calls"][index] = value
        with pytest.raises(ValueError):
            evolution.validate_screen(bad, choice, champion, history=history)
    for short in (None, [False, 1, 2], [0, 1, 3.0], [1, 2, 3], [0, 1, 4]):
        with pytest.raises(ValueError):
            layout_policy.validate(dict(choice["layout"], short_bits=short))


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize(
    "cap,count,lead", [(2, 10, 0), (3, 7, 0), (4, 6, 0), (2, 10, 1), (2, 10, 2)]
)
def test_synthetic_counts(worker, monkeypatch, tmp_path, cap, count, lead, ordered):  # noqa: F811
    worker._moe_ordered = ordered
    layout = _layout(*_setup())
    plan = dict(ttft_policy.DEFAULT, layout=layout)
    for k, v in {
        "MIXED": mixed_policy.VERSION,
        "LEAD_PROTOCOL": mixed_policy.DEEP,
        "HEADER": layout["sha256"],
        "SHORT_BITS": "[0,1,2]",
    }.items():
        monkeypatch.setenv("IRONMULE_MOE_" + k, v)
    if cap > 2:
        plan["short"] = worker._moe_short = cap
        monkeypatch.setenv("IRONMULE_MOE_SHORT", str(cap))
    if lead:
        plan["lead"] = worker._moe_lead = lead
        monkeypatch.setenv("IRONMULE_MOE_LEAD", str(lead))
    short, long = [11], [13]
    decode = worker._decode

    def observe(rows):
        if 16 < len(rows) <= 128:
            short[0] += 39
        if len(rows) == 298:
            long[0] += 39
        return decode(rows)

    worker._decode = observe
    monkeypatch.setattr(ggml_bridge, "_short_counter", lambda *args: lambda: short[0])
    monkeypatch.setattr(ggml_bridge, "_layout_counter", lambda *args: lambda: long[0])
    sample = strategy_probe.probe(tmp_path)
    assert sample["execution"]["short_calls"] == [0] * 8 + [39 * count] * 2
    delayed = (11, 11) if lead else {2: (11, 12), 3: (9, 9), 4: (7, 9)}[cap]
    assert sample["mixed"]["short_calls"] == [39 * n for n in delayed]
    ttft_policy.check_dispatch(sample, plan)
