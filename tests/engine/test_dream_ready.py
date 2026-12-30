"""Contract checks for the measured admission diagnostic and its safety boundaries."""

from copy import deepcopy

import pytest

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory
from lab.portable_gpu import dream_ready_collect as preflight
from lab.portable_gpu import dream_ready_study as study

p = study.p
plan = study.plan
grade = study.grade


class Codec:
    eos_token_ids = (0,)
    n_vocab = 300

    @staticmethod
    def encode(s):
        return list(s.encode())

    @staticmethod
    def decode(ids):
        return bytes(ids).decode()

    @staticmethod
    def apply_chat_template(messages, **options):
        s = messages[0]["content"]
        n = 55 if s.startswith("Given") else 26
        return list(bytes.fromhex(sha(s.encode())) * 2)[:n]


def test_prespecified_family_stops_without_reading_holdout():
    calls = []

    def request(t, k):
        calls.append(t.key)
        assert int(t.key[0]) < 5
        return (
            [50]
            if t.key == "1.26.1" and t.prompt.startswith("Repeat")
            else Codec.encode(t.expected)
        ) + [0], "eos"

    decision = p.choose(Codec(), request)
    assert decision["selected"] == "question" and decision["answers"] == 20
    assert decision["correct"] == 19 and len(set(calls)) == 16
    assert decision["attempts"][0]["checks"][0] == "text"
    assert not decision["repeat"] and not plan.proposal(decision)["training_allowed"]


def test_shared_failure_ends_all_families_no_reselection():
    def request(t, k):
        return [49] * p.LIMIT, "length"

    gate = p.choose(Codec(), request)
    assert gate["selected"] is None and gate["answers"] == 8 and gate["correct"] == 0
    with pytest.raises(ValueError, match="preflight"):
        plan.proposal(gate)


def test_grade_requires_exact_bytes_eos_and_token_ids():
    t = p.task("repeat", 3, 26, 1)
    assert t.grade(" 3") and p.quality(Codec(), t, [32, 51, 0], "eos") == "text"
    with pytest.raises(ValueError, match="stop count"):
        p.quality(Codec(), t, [51], "length")
    with pytest.raises(ValueError, match="tokens"):
        p.quality(Codec(), t, [0, 51, 0], "eos")

    class Noncanonical(Codec):
        @staticmethod
        def decode(ids):
            return "3"

    assert p.quality(Noncanonical(), t, [52, 0], "eos") == "tokenization"


def test_lost_process_cannot_reclaim(tmp_path, monkeypatch):
    db = Memory(tmp_path / "history")
    parent = db.append("ready.test", {}, {})
    monkeypatch.setattr(p, "design", lambda _: (parent, {"fixed": True}))

    def abort(_):
        raise TimeoutError

    with pytest.raises(TimeoutError):
        preflight.execute(db, abort)
    with pytest.raises(ValueError, match="spent"):
        preflight.execute(db, abort)
    assert db.verify()["entries"] == 2
    with pytest.raises(ValueError, match="changed claim"):
        plan.save(
            db, "claim", p.scope("probe", "collect"), {"fixed": False}, [parent], {}
        )


@pytest.fixture(scope="module")
def data():
    return plan.sealed.read("epyc-ready-http", study.PIN)


def test_heldout_and_full_projection_are_bound(data):
    gate = plan.sealed.read("epyc-ready-preflight", plan.PIN)["gate"]
    design = plan.proposal(gate)
    assert len(data["waves"]) == 24 and data["plan"] == sha(encode(design))
    seen = set()
    times = []
    for wave in data["waves"]:
        tasks = plan.tasks(design["family"], wave["load"], wave["direction"])
        assert wave["lead"] == (7 if wave["load"] == "late" else len(tasks))
        for t in tasks:
            key = t.key
            assert key.split(".")[0] in "56789"
            j = wave["jobs"][key]
            c = wave["clients"][key]
            assert c["answer"] == t.expected and c["tokens"] == len(t.expected) + 1
            assert c["id"] == j["id"] and c["id"] not in seen
            seen.add(c["id"])
        spans = study.path.classify(wave["calls"])
        if wave["full"]:
            for key, j in wave["jobs"].items():
                times.append(study.path.breakdown(key, j, wave["clients"][key], spans))
        else:
            assert not spans
    assert len(seen) == 272 and len(times) == 136


def synthetic():
    ids = [2, 5]
    link = "b" * 64
    j = {
        "id": link,
        "submitted": 2,
        "queued": 3,
        "dispatch": 5,
        "admit": 6,
        "batch": 0,
        "slot": 0,
        "first": 8,
        "ticks": [9, 15],
        "finished": 16,
        "tokens": [1, 0],
        "reason": "eos",
        "worker": [[10, 1], [16, 0]],
        "finish": "stop",
        "terminal": 17,
        "digest": sha(encode(ids)),
    }
    c = {
        "id": link,
        "sent": 1,
        "first": 12,
        "last": 12,
        "done": 18,
        "reason": "stop",
        "prompt": 2,
        "tokens": 2,
        "answer": "1",
    }
    return ids, j, c


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda j, c: c.update(id="a" * 64),
        lambda j, c: j.update(digest="d" * 64),
        lambda j, c: j.update(queued=6),
        lambda j, c: c.update(done=16),
        lambda j, c: j.update(worker=[[10, 1], [16, 1]]),
        lambda j, c: j.update(worker=[[8, 1], [16, 0]]),
        lambda j, c: c.update(first=9),
        lambda j, c: c.update(reason="length"),
        lambda j, c: c.update(tokens=1),
        lambda j, c: c.update(prompt=True),
    ],
)
def test_wrong_request_clocks_frames_or_count_rejected(corrupt):
    ids, j, c = synthetic()
    corrupt(j, c)
    with pytest.raises(ValueError):
        grade.identity("k", ids, j, c, 20, set())


def test_duplicate_http_identity_cannot_vote_twice():
    seen = set()
    ids, j, c = synthetic()
    grade.identity("k", ids, j, c, 20, seen)
    with pytest.raises(ValueError, match="identity"):
        grade.identity("k", ids, j, c, 20, seen)


def test_overlap_clipped_on_both_sides_and_counted_once():
    spans = [(1, 6, {"another"}, "prefill"), (7, 8, {"k"}, "prefill")]
    _, j, c = synthetic()
    d = study.path.breakdown("k", j, c, spans)
    assert (
        d["ttft"] == 11
        and d["peer_prefill_share"] == 3 / 11
        and d["own_batch_share"] == 1 / 11
    )
    with pytest.raises(ValueError, match="outside"):
        study.path.breakdown("another", j, c, spans)
    with pytest.raises(ValueError, match="nonserial"):
        study.path.classify([[0, 1, 6, "", ["a"], []], [0, 5, 8, "", ["b"], []]])


def test_ablation_and_controls_are_not_interchangeable(data):
    wave = deepcopy(
        next(b for b in data["waves"] if b["arm"] == "S" and b["load"] == "late")
    )
    wave["full"] = False
    ids = {k: [0] * c["prompt"] for k, c in wave["clients"].items()}
    with pytest.raises(ValueError, match="instrumented"):
        grade.verify_counts(wave, ids)


def test_failed_reference_cannot_generate_an_assessment():
    decision = study.feedback.diagnose(
        {"repeat": False, "stopped": "reference", **p.DENY}, {"forecast": {}, **p.DENY}
    )
    assert (
        not decision["tested"]
        and not decision["repeat"]
        and not decision["rank_change"]
    )
    assert not any(decision[k] for k in p.DENY)
