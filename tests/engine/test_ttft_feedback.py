"""Past-only probe calibration, independent vetoes and local branch isolation."""
import copy
import math
from statistics import median
from types import SimpleNamespace

import pytest
from test_generation_history import _comparison
from test_layout_generation import (  # noqa: F401
    _isolated,
    _screen,
    _telemetry,
    original,
    routes,
)
from test_paired_watch import archive  # noqa: F401
from test_ttft_policy import _per_request

from ironmule import (
    dream,
    evolution,
    layout_codegen,
    reduction_policy,
    ttft_feedback,
    ttft_policy,
)
from ironmule._experience_store import encode, sha
from ironmule.experience import Memory
from lab.portable_gpu import generation_history as journal
from lab.portable_gpu import generations, paired_watch, reduction_session

CHAMPION = {"runtime": {"ttft_feedback": ttft_feedback.VERSION}, "binary": {"libggml-cuda.so": "d"*64}}
PARENT = "a"*64
WINNER = {"status": "passed", "active": PARENT, "champion": "origin"}


def _example():
    initial = ttft_policy.start(CHAMPION, [], protocol=ttft_policy.POOLED, active=PARENT, history=[WINNER])
    predicted = [0.]*9 + [.2, .2, 0.]
    return {"champion": PARENT, "active": PARENT, "status": "veto", "strategy": "e"*64,
            "feedback": {"context": initial["feedback"]["context"], "probe": predicted, "specialized": predicted,
                         "orders": [[.1]*12, [0.]*12]}}


def _rank(history):
    screen = ttft_policy.start(CHAMPION, [], protocol=ttft_policy.POOLED, active=PARENT, history=history)
    while (plan := ttft_policy.next_plan(screen)) is not None:
        sample = _per_request(plan)
        if not any(plan[k] for k in ("triple", "burst", "tile", "ordered", "packed")):
            # Stripe 8 has the better small-width forecast. Stripe 32 has
            # headroom at width 16, where earlier forecasts were optimistic.
            scales = {8: [.97]*6+[1.]*4, 32: [1.]*6+[.96]*2+[1.]*2}.get(plan["stripe"], [1.]*10)
            groups = [[v*a for v in g] for g, a in zip(sample["first_ms"], scales, strict=True)]
            sample.update(first_ms=groups, prefill=list(map(median, groups)), p95=list(map(max, groups)))
        if plan["stripe"] == 8:
            sample["decode"] = [9.6]*10
        screen["rows"].append({"plan": plan, "sample": sample})
    best = evolution.winner(screen)
    evolution.validate_screen(screen, best, CHAMPION, history=history)
    return screen, best


def test_learned_shortfall_changes_nomination_and_rejects_a_forged_correction():
    example = _example()
    assert _rank([WINNER])[1]["stripe"] == 8
    screen, best = _rank([example])
    assert best["stripe"] == 32
    model = screen["feedback"]
    assert model["trials"] == 1
    assert model["correction"] == [0.]*9 + [round(math.log(1.2)/5, 9)]*2 + [0.]
    with pytest.raises(ValueError, match="history"):
        evolution.validate_screen(screen, best, CHAMPION, history=[])
    with pytest.raises(ValueError, match="different parent"):
        ttft_feedback.bind(screen, "f"*64)
    model["correction"][9] = 0.
    with pytest.raises(ValueError, match="history"):
        evolution.validate_screen(screen, best, CHAMPION, history=[example])
    del screen["feedback"]
    with pytest.raises(ValueError, match="missing latency feedback"):
        evolution.validate_screen(screen, best, CHAMPION, history=[example])


def test_stale_incomplete_repeated_or_malformed_feedback_cannot_act_as_evidence():
    e = _example()

    def fit(history, champion=CHAMPION):
        return ttft_policy.start(champion, [], protocol=ttft_policy.POOLED,
                                 active=PARENT, history=history)["feedback"]

    for status in ("passed", "revoked"):
        assert fit([e, {"status": status, "active": PARENT}])["trials"] == 0
    assert fit([dict(e, status="error")])["trials"] == 0
    assert fit([dict(e, champion="b"*64)])["trials"] == 0
    assert fit([e], dict(CHAMPION, hardware={"device_sha256": "0"*64}))["trials"] == 0
    assert fit([e], dict(CHAMPION, binary={"libggml-cuda.so": "1"*64}))["trials"] == 0
    with pytest.raises(ValueError, match="active decision"):
        fit([dict(e, active="c"*64)])
    with pytest.raises(ValueError, match="repeated"):
        fit([e, e])
    with pytest.raises(ValueError, match="vector"):
        fit([dict(e, feedback=dict(e["feedback"], probe=[math.inf]*12))])
    with pytest.raises(ValueError, match="order"):
        fit([dict(e, feedback=dict(e["feedback"], orders=[[0.]*12]))])
    with pytest.raises(ValueError, match="per-request"):
        ttft_policy.start(CHAMPION, [], active=PARENT, history=[WINNER])


@pytest.mark.skipif(dream._lib() is None, reason="Rust Dream library required")
def test_veto_is_one_training_row_after_reopening_and_keeps_the_winner(
        tmp_path, monkeypatch, archive, original):  # noqa: F811
    base = {k: v for k, v in archive["scope"].items() if k not in ("shape", "binary", "generated_sha256")}
    base["runtime"].update(group_equal_prompts=True, prefill_pair_limit=2, ttft_feedback=ttft_feedback.VERSION)
    base["hardware"].update(cc="8.6", device_sha256="c"*64, driver="fixture", vram_mib=46000)
    origin = dict.fromkeys(paired_watch.NATIVE.values(), "a"*64)
    timings = [{"threads": t, "parts": p, "rows": width, "us": float(width)}
               for t, p in reduction_policy.ARMS for width in reduction_policy.WIDTHS]
    args = SimpleNamespace(bindings=tmp_path, build=tmp_path, jobs=1, state=tmp_path, layout_routes=routes())
    memory = Memory(tmp_path / "experience")
    for i, digit in enumerate("bc"):
        h = journal.load(memory, base)
        calibration = memory.append(journal.CALIBRATION, base, {"timings": timings, "binary": origin, "at_ns": i})
        binary = {**origin, "libggml-cuda.so": digit*64}
        check = _isolated(memory, base, h, monkeypatch) if i else None
        screen, confirmation = _screen(args, h, monkeypatch, binary) if i else (None, None)
        proposal, model = journal.propose(memory, base, h, calibration, timings, screen=screen)
        data, source, canary = _comparison(archive, base, h, model["shape"], binary, 100, 110 if i else 88, origin)
        header = None
        if i:
            assert screen["feedback"]["trials"] == 0
            plan = model["strategy"]
            data["scope"]["strategy"] = plan
            data.update(screen=screen, confirmation=confirmation, layout_test=check)
            for period in data["rounds"]:
                arm = next(a for a in period["arms"] if a["name"] == "B")
                for phase in ("before", "after"):
                    _telemetry(arm[phase], plan)
            altered = copy.deepcopy(data)
            altered["screen"]["feedback"]["trials"] = 2
            assert paired_watch.judge(altered)["status"] == "invalid"
            wrong = copy.deepcopy(data)
            wrong["screen"]["feedback"]["parent"] = "0"*64
            assert paired_watch.judge(wrong)["status"] == "invalid"
            mismatch = copy.deepcopy(data)
            sample = mismatch["rounds"][0]["arms"][1]["result"]["copy_waves"][0]["requests"][0]
            sample["prompt_tokens"] += 1
            sample["total_tokens"] += 1
            excluded = paired_watch.judge(mismatch)
            assert excluded["status"] == "veto" and "feedback" not in excluded["observation"]
            header = layout_codegen.generate(original[0]["src/ggml-cuda/mmq.cuh"], tuple(plan["layout"]["bits"]))
        verdict = reduction_session.watch(data)
        assert verdict["status"] == ("veto" if i else "passed"), verdict["reasons"]
        if i:
            forged = copy.deepcopy(verdict)
            vector = forged["observation"]["feedback"]["probe"]
            vector[vector.index(0.)] = False
            assert forged == verdict and encode(forged) != encode(verdict)
            with pytest.raises(ValueError, match="unverified generation"):
                journal.decide(memory, base, h, proposal, data, source, journal.ORACLE, forged,
                               None, .1, layout_header=header)
            assert journal.load(memory, base).state == h.state
        journal.decide(memory, base, h, proposal, data, source, journal.ORACLE, verdict,
                       None if i else canary, .1, layout_header=header)

    reopened = journal.load(Memory(memory.root), base)
    assert reopened.state.active == h.state.active and reopened.state.generation == 1
    assert reopened.watch[-1]["strategy"] == sha(encode(plan))
    assert len(reopened.watch[-1]["feedback"]["orders"]) == 2
    # A new process has neither the CLI argument nor an in-memory trace.
    fresh = SimpleNamespace(bindings=tmp_path, build=tmp_path, jobs=1, state=tmp_path)
    fresh.layout_routes = generations._routes(fresh, reopened, Memory(memory.root), base)
    assert fresh.layout_routes == routes()
    following, _ = _screen(fresh, reopened, monkeypatch, binary)
    assert following["feedback"]["trials"] == 1 and max(following["feedback"]["correction"]) > 0
    assert evolution.winner(following) != plan
    assert not journal.load(memory, dict(base, hardware={"device_sha256":"d"*64})).watch
    remote = Memory(tmp_path / "receiver")
    remote.import_file(memory.export(tmp_path / "portable.zip"))
    imported = journal.load(remote, base)
    assert not imported.watch and generations._routes(fresh, imported, remote, base) is None
    journal.withdraw(memory, base, reopened, "operator")
    withdrawn = journal.load(memory, base)
    assert generations._routes(fresh, withdrawn, memory, base) is None


def test_repeat_risk_combines_different_weak_widths_without_double_counting():
    model = {"trials": 1, "correction": [.03, 0., 0., .03, 0., 0.] + [0.]*6}
    controls = [_per_request(ttft_policy.DEFAULT)]
    a, b = (copy.deepcopy(controls[0]) for _ in range(2))
    for row, offset in ((a, 0), (b, 2)):
        for i in (offset, offset+1):
            row["first_ms"][i] = [.9*x for x in row["first_ms"][i]]
    first, second = (ttft_feedback.penalty(model, [s], controls) for s in (a, b))
    joint = ttft_feedback.penalty(model, [a, b], controls)
    assert joint > max(first, second)
    assert joint == pytest.approx(.5*(.03+.06/12))
    assert joint == ttft_feedback.penalty(model, [b, a], controls*2)


def test_wrong_history_type_cannot_pass_equal_value_check(monkeypatch):
    h = journal.History(journal.champion_store.State(), None, None,
                        [{"status": "veto", "control_spread": 0.0}], [], {}, {})
    supplied = copy.deepcopy(h)
    supplied.watch[-1]["control_spread"] = False
    assert supplied == h
    monkeypatch.setattr(journal, "load", lambda *_: h)
    with pytest.raises(ValueError, match="mismatched generation history"):
        journal.decide(None, {}, supplied, None, {"scope": {"shape": [256, 64]}},
                       b"", journal.ORACLE, {}, None, .1)
