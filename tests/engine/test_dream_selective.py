"""The recorded crossed trial must survive replay without a new candidate run."""

import json
from collections import Counter
from copy import deepcopy
from itertools import pairwise
from pathlib import Path

import pytest

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory
from lab.portable_gpu import dream_selective_meta as meta

study = meta.study
trial = study.trial
RESULTS = Path(study.__file__).parent / "results"
RECEIPT = RESULTS / "epyc-selective-20261226.json"


@pytest.fixture
def plan():
    data = (RESULTS / "epyc-selective-plan-20261226.json").read_bytes()
    assert (
        sha(data) == "2b0a5b9943da56b01aafc7fca4feda1bf2c2b28565fa9a1a88ab7d2a6d680074"
    )
    return json.loads(data)


def test_balance_and_negative_controls(plan):
    assert [list(x) for x in trial.schedule()] == plan["blocks"]
    assert plan["rank"] == list("SBL")
    assert len(set(plan["prompts"].values())) == 10
    for lead in (0, 1):
        assert len({trial.tasks(s)[lead].prompt for s in trial.SEEDS}) == 10
        orders = [o for _, i, o in trial.schedule() if i == lead]
        assert len(orders) == 20
        assert all(x == y[::-1] for x, y in zip(orders[::2], orders[1::2], strict=True))
        for pos in range(5):
            assert Counter(o[pos] for o in orders) == dict.fromkeys(trial.ARMS, 4)
        counts = Counter(pair for order in orders for pair in pairwise(order))
        assert len(counts) == 20 and set(counts.values()) == {4}
    p = plan["predictions"]
    assert p["0"]["S"]["propagated"]["first55"] == 1
    assert (
        p["1"]["S"]["propagated"]["first55"] < 1 == p["1"]["S"]["own_only"]["first55"]
    )
    assert trial.route(plan, "S")["calls"] == {"26": 368, "55": 0}
    assert trial.route(plan, "L")["calls"] == {"26": 0, "55": 368}
    with pytest.raises(ValueError):
        trial.route(plan, "M")


@pytest.fixture
def replay(plan, monkeypatch):
    # Unit tests replay the real clocks, hits and IDs with a reference lookup.
    # The offline study also does full prompt rendering and actual GGUF decoding.
    raw = study._read(RECEIPT, meta.PIN)
    assert raw["reference"]["plan"] == raw["candidate"]["plan"] == sha(encode(plan))
    lookup = {}

    def render(tok, task):
        return [
            ord(c)
            for c in sha(task.prompt.encode())[: 26 if ":capital" in task.key else 55]
        ]

    monkeypatch.setattr(trial.native.trace, "render", render)
    for name in ("reference", "candidate"):
        for row in raw[name]["rows"]:
            tasks = trial.tasks(row["seed"])
            if name == "reference":
                for t, ids in zip(tasks, row["runs"][0]["tokens"], strict=True):
                    lookup[tuple(ids[:-1])] = t.expected
            row["prompts"] = [sha(encode(render(None, t))) for t in tasks]

    class Tok:
        n_vocab = 250000
        eos_token_ids = (248046,)

        def decode(self, ids):
            return lookup.get(tuple(ids), "wrong")

    return raw, raw["candidate"]["native"]["backend/CPU"], Tok()


@pytest.fixture
def result(replay, plan):
    r = study.analyze(plan, *replay)
    return {**r, "plan": plan, "receipts": meta.PIN}


def test_precommitted_variant_rejected_and_selective_transfer_withheld(result):
    r = result["report"]
    assert r["result"] == "reject" and not any(result[k] for k in trial.DENY)
    assert sum(v["unchanged_correct"] for v in r["totals"].values()) == 440
    assert {k: v["hits"] for k, v in r["totals"].items()} == {
        "A": 0,
        "X": 0,
        "R": 0,
        "S": 14720,
        "L": 14720,
        "B": 29440,
    }
    assert [r["arms"][k]["passing"] for k in "SLB"] == [9, 11, 14]
    assert r["arms"]["S"]["veto"]["throughput"] == 22
    assert r["arms"]["S"]["control_ratios"]["55"]["call26"] < 1
    assert r["arms"]["S"]["control_ratios"]["26"]["call26"] > 1
    d = meta.diagnose(result)
    assert d["signals"]["call26"] == {
        "midpoint": True,
        "faster": False,
        "withhold": True,
    }
    assert "call55" not in d["signals"]
    assert all(v["withhold"] for v in d["signals"].values())
    s = d["routes"]["S"]
    assert (s["pass_both"], s["pass_one"], s["pass_neither"]) == (1, 7, 12)
    assert s["prior_losses"] == 12 and s["prior_events"] == 20
    assert s["faster_call_lost_pair"] == 7
    assert not d["repeat_allowed"] and not d["ranking_update"]


@pytest.mark.parametrize(
    "kind",
    [
        "hit",
        "decode",
        "sentinel",
        "core",
        "order",
        "digest",
        "clock",
        "route",
        "reversal",
        "claim",
        "cost",
        "copy",
    ],
)
def test_failed_accounting_fails_closed(plan, replay, kind):
    raw, pin, tok = replay
    data = raw["candidate"]
    first = data["rows"][0]
    run = next(r for r in first["runs"] if r["arm"] == "S")
    if kind == "hit":
        run["hits"].reverse()
    if kind == "decode":
        run["decode_hits"] = 1
    if kind == "sentinel":
        data["negative"][1] += 1
    if kind == "core":
        data["cores"] = [1, 2]
    if kind == "order":
        first["runs"].reverse()
    if kind == "digest":
        pin = "a" * 64
    if kind == "clock":
        run["ns"] = True
    if kind == "route":
        run["arm"] = "L"
    if kind == "reversal":
        data["rows"].pop()
    if kind == "claim":
        plan["rank"].reverse()
    if kind == "cost":
        run["ns"] = trial.LIMIT_NS + 1
    if kind == "copy":
        src = first["runs"][0]
        run.update({k: deepcopy(src[k]) for k in ("ns", "calls")})
    with pytest.raises(ValueError):
        study.analyze(plan, raw, pin, tok)


def test_changed_one_token_blocks_a_repeated_win(plan, replay):
    raw, pin, tok = replay
    row = next(row for row in raw["candidate"]["rows"] if row["seed"] == 71016)
    run = next(r for r in row["runs"] if r["arm"] == "B")
    run["tokens"][1][0] = 42
    r = study.analyze(plan, raw, pin, tok)
    assert r["report"]["totals"]["B"]["regression"] == 1
    assert (
        r["report"]["arms"]["B"]["veto"]["accuracy"]
        == r["report"]["arms"]["B"]["veto"]["oracle"]
        == 1
    )
    assert not any(v["any_pass"] for v in r["search"]["summary"].values())


def test_identical_budget_time_charged_and_exact_random_tail(result):
    stats = result["search"]
    for row in stats["per_seed"]:
        assert len(row["methods"]["random"]) == 6
        for paths in row["methods"].values():
            for e in paths:
                assert len(set(e["path"])) == 2
                assert e["measured_ns"] == sum(
                    row["costs"][k] for k in "AX" + e["path"]
                )
                assert e["measured_ns"] <= stats["reserved_seconds"] * 10**9
        assert row["methods"]["coordinate"] == row["methods"]["grid"]
    summary = stats["summary"]
    assert summary["dream"]["any_pass"] == 0.1
    assert summary["random"]["any_pass"] == pytest.approx(1 / 15)
    assert summary["random"]["first_best"] > summary["dream"]["first_best"]
    assert summary["random"]["by_deadline"][1] > summary["dream"]["by_deadline"][1]
    d = meta.diagnose(result)
    assert d["search"]["any_pass"]["random_at_least_as_many"] == [2, 3]
    assert not d["search"]["best_seen"]["ahead_after_each_omission"]
    result["search"]["per_seed"][0]["methods"]["dream"][0]["path"] = "LB"
    with pytest.raises(ValueError, match="changed path"):
        meta.diagnose(result)


def test_coordinate_cannot_peek_and_never_uses_an_inaccurate_neighbor():
    calls = []

    def observe(arm):
        calls.append(arm)
        return (int(arm == "S"), int(arm == "S"), 0.97)

    paths = study.search.paths("SBL", observe)
    assert calls == list("SL")
    assert paths["coordinate"] == ["SL", "LB"]
    with pytest.raises(ValueError):
        study.search.account("SS", {}, {})


@pytest.mark.parametrize("kind", ["increase", "elapsed", "filter"])
def test_budget_or_sample_change_is_rejected(result, kind):
    cells = result["report"]["cells"]
    plan = result["plan"]
    if kind == "increase":
        plan["probes"] += 1
    if kind == "elapsed":
        cells[0]["arms"]["L"]["clock"]["elapsed"] = trial.LIMIT_NS + 1
    if kind == "filter":
        cells.pop()
    with pytest.raises(ValueError):
        study.search.compare(plan, cells)


def test_claim_survives_timeout_and_allows_only_receipt_recovery(
    tmp_path, monkeypatch, plan, replay
):
    raw, pin, tok = replay
    monkeypatch.setattr(trial, "propose", lambda parent, proof: plan)
    path = tmp_path / "store"
    db = Memory(path)
    parent = db.append("bound", {}, {})

    def timeout(actual):
        assert study._record(db, "claim")["payload"] == actual
        raise TimeoutError

    args = (parent, None, None, pin, tok)
    with pytest.raises(TimeoutError):
        study.study(db, *args, run=timeout)
    with pytest.raises(ValueError, match="spent"):
        study.study(Memory(path), *args, run=timeout)
    final = study.study(db, *args, receipts=raw)
    assert final == study.study(Memory(path), *args, run=timeout)
    assert db.verify()["entries"] == 3
    raw["candidate"]["negative"][0] += 1
    with pytest.raises(ValueError, match="conflicting"):
        study.study(db, *args, receipts=raw)
    plan["effects"]["26"] = 0
    with pytest.raises(ValueError, match="precommitment"):
        study.study(db, *args)


def test_unknown_evidence_never_accepted():
    with pytest.raises(ValueError, match="digest"):
        study._read(RECEIPT, "a" * 64)
