"""Contract tests for the bounded experiment, independent of the model worker."""

import sqlite3

import pytest

from ironmule import experience
from ironmule._experience_store import DB
from lab.portable_gpu import dream_learning as learn
from lab.portable_gpu import dream_session as session
from lab.portable_gpu import dream_study


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    def validate(sample, reference, plan, binary):
        assert binary == ("incumbent" if plan is None else "screen")
        if reference and reference["digest"] != sample["digest"]:
            raise ValueError("answer changed")
        if sample["action"] != plan:
            raise ValueError("incorrect action")

    monkeypatch.setattr(session, "_design", lambda *_: list(range(6)))
    monkeypatch.setattr(session, "_validate", validate)
    monkeypatch.setattr(learn.mirror, "_cost", lambda sample: sample["row"])
    return (
        tmp_path / "trial",
        {"binary": "incumbent", "device": "gpu0"},
        {"baseline": None, "screen_binary": "screen"},
        learn.fit([]),
    )


def _answer(request):
    i = request["action"]
    return {
        "sample": {
            "action": i,
            "digest": "ok",
            "row": [(100 + i * 2 if i else 100) + request["ordinal"]] * 8,
        }
    }


def test_seals_forecast_before_repeat_and_reconstructs_when_restarted(prepared):
    calls = []

    def probe(ticket, request):
        assert not request["serving_authorized"] and not request["g2"]
        assert session.step(*prepared, ticket=ticket) == {
            "ticket": ticket,
            "request": request,
        }
        calls.append(request)
        return _answer(request)

    done = session.investigate(*prepared, probe)
    assert done["result"]["status"] == "review" and "analysis" in done["result"]
    assert session.step(*prepared, ticket=done["ticket"]) == done
    assert len(calls) == 10
    assert [r["action"] for r in calls] == [None, 0, 1, 2, 3, 3, 2, 1, 0, None]
    assert all(r["prediction"] is None for r in calls[:5])
    assert calls[5]["prediction"]["actions"] == [0, 1, 2, 3]
    assert all(r["prediction"] == calls[5]["prediction"] for r in calls[6:])
    with pytest.raises(ValueError):
        session.step(*prepared, ticket=done["ticket"], reply={"failure": "timeout"})
    with pytest.raises(ValueError):
        session.investigate(*prepared, probe)
    assert len(calls) == 10


def test_replayed_issuance_wrong_hardware_and_duplicate_reply_cannot_advance(prepared):
    first = session.step(*prepared)
    with pytest.raises(ValueError):
        session.step(*prepared)
    for i, change in [
        (1, {"device": "gpu1"}),
        (2, {"screen_binary": "another"}),
        (3, {"hosts": 2}),
    ]:
        changed = list(prepared)
        changed[i] = {**prepared[i], **change}
        with pytest.raises(ValueError, match="origin"):
            session.step(*changed, ticket=first["ticket"])
    second = session.step(
        *prepared, ticket=first["ticket"], reply=_answer(first["request"])
    )
    with pytest.raises(ValueError, match="stale"):
        session.step(*prepared, ticket=first["ticket"], reply=_answer(first["request"]))
    bad = _answer(second["request"])
    bad["sample"]["digest"] = "wrong"
    closed = session.step(*prepared, ticket=second["ticket"], reply=bad)
    assert closed["result"]["failure"] == "invalid_sample"
    assert "analysis" not in closed["result"]


def test_retry_after_crash_is_not_implicit(prepared):
    issued = []

    def interrupted(ticket, request):
        issued.append(ticket)
        raise TimeoutError

    with pytest.raises(TimeoutError):
        session.investigate(*prepared, interrupted)
    with pytest.raises(ValueError):
        session.investigate(*prepared, interrupted)
    assert len(issued) == 1
    closed = session.step(*prepared, ticket=issued[0], reply={"failure": "crash"})
    assert closed["result"]["failure"] == "crash"
    assert closed["result"]["status"] == "stopped"
    assert "request" not in closed


def test_database_corruption_stops_before_a_new_probe(prepared):
    current = session.step(*prepared)
    with sqlite3.connect(prepared[0] / "session" / DB) as db:
        db.execute("UPDATE records SET body=x'0011' WHERE seq=1")
    with pytest.raises(ValueError, match="damaged"):
        session.step(
            *prepared, ticket=current["ticket"], reply=_answer(current["request"])
        )


def test_duplicate_matrix_is_not_a_repeat(prepared):
    def duplicate(ticket, request):
        row = _answer(request)
        row["sample"]["row"] = [1] * 8
        return row

    closed = session.investigate(*prepared, duplicate)
    assert closed["result"]["failure"] == "duplicate_repeat"
    assert "analysis" not in closed["result"]


def test_parent_and_record_content_are_both_mandatory_on_restart(tmp_path):
    path = tmp_path / "records"
    journal = dream_study.Journal(path, restart=False)
    first = journal.append("predict", {"choice": 0})
    last = journal.append("check", {"choice": 1}, [first])
    journal.finish()
    with pytest.raises(ValueError):
        dream_study.Journal(path, restart=False)
    restored = dream_study.Journal(path, restart=True)
    with pytest.raises(ValueError, match="replay"):
        restored.append("predict", {"choice": 1})
    assert restored.append("predict", {"choice": 0}) == first
    with pytest.raises(ValueError, match="replay"):
        restored.append("check", {"choice": 1})
    assert restored.append("check", {"choice": 1}, [first]) == last
    restored.finish()
    experience.Memory(path).append("extra", {}, {})
    with pytest.raises(ValueError, match="extra"):
        restored.finish()
    with pytest.raises(ValueError, match="missing"):
        dream_study.Journal(tmp_path / "absent", restart=True)


def test_local_adapter_pins_incumbent_blocks_cooldown_and_stops_on_device_change(
    prepared, monkeypatch
):
    from time import monotonic
    from types import SimpleNamespace

    from ironmule import ttft_feedback
    from lab.portable_gpu import (
        champion_store,
        cuda_dream,
        generation_history,
        generations,
        strategy_search,
    )

    folder, champion, screen, model = prepared
    args = SimpleNamespace(state=folder, build=folder / "build", timeout=10)
    base = {"hardware": {"device": "gpu0"}, "runtime": {}}
    state = champion_store.State(1, "e", "active", 1)
    h = SimpleNamespace(champion=champion, state=state, watch=[], trials=[])
    blocked = {"blocked": True}
    screen["wave"] = {"mixed": "mix", "lead": "proto", "stagger": 7}
    probes = []

    def measure(args, path, plan, label, **kwargs):
        assert label.startswith("dream-") and path.parent.name == "dream-diagnostic"
        assert kwargs["frozen"] == ("incumbent" if plan is None else "screen")
        assert kwargs["stagger"] == 7 and kwargs["lead_protocol"] == "proto"
        probes.append(plan)
        return _answer({"action": plan, "ordinal": len(probes) - 1})["sample"]

    monkeypatch.setattr(generations, "binding", lambda _: base)
    monkeypatch.setattr(generation_history, "load", lambda *_: h)
    monkeypatch.setattr(champion_store, "load", lambda *_: state)
    monkeypatch.setattr(ttft_feedback, "enabled", lambda _: True)
    monkeypatch.setattr(generations, "_routes", lambda *_: ["verified"])
    monkeypatch.setattr(generations, "_evolving", lambda *_: True)
    monkeypatch.setattr(generations, "_progress", lambda *a, **k: blocked)
    monkeypatch.setattr(session.ttft_policy, "start", lambda *a, **k: screen)
    monkeypatch.setattr(
        cuda_dream,
        "_hardware",
        lambda: base["hardware"] if len(probes) < 2 else {"device": "gpu1"},
    )
    monkeypatch.setattr(cuda_dream, "_binary", lambda _: screen["screen_binary"])
    monkeypatch.setattr(strategy_search, "_probe", measure)
    deadline = monotonic() + 300
    with pytest.raises(ValueError, match="paused"):
        session.diagnose_local(args, model, deadline=deadline)
    blocked["blocked"] = False
    with pytest.raises(ValueError, match="budget"):
        session.diagnose_local(args, model, deadline=monotonic() + 30)
    assert not probes
    closed = session.diagnose_local(args, model, deadline=deadline)
    assert probes == [None, 0] and closed["result"]["failure"] == "cancelled"
    assert not closed["result"]["serving_authorized"] and not closed["result"]["g2"]
    with pytest.raises(ValueError, match="already exists"):
        session.diagnose_local(args, model, deadline=deadline)
    assert probes == [None, 0]
