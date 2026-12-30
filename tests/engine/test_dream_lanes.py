"""Crossed ablation protocol fixtures, never hardware evidence."""

import json
from copy import deepcopy

import pytest

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory
from lab.portable_gpu import dream_lanes_study as study

g, p, m = study.grade, study.plan, study.meta
native = {k: sha(encode(k)) for k in g.probe.CPU_LIBS}


class Tokenizer:
    eos_token_ids = (0,)
    n_vocab = 100

    def __init__(self):
        self.map = {}
        for seeds in p.STAGES:
            for seed in seeds:
                tasks = g.paired_35b._workload(seed)[1][-1]
                for i, t in enumerate(tasks):
                    self.map[t.prompt] = (i, t.expected)

    def apply_chat_template(self, messages, **kwargs):
        prompt = messages[0]["content"]
        return [list(self.map).index(prompt) + 1] * [55, 26][self.map[prompt][0]]

    def decode(self, ids):
        return list(self.map.values())[ids[0] - 1][1]


def fixture(seeds):
    tokenizer = Tokenizer()
    rows = []
    for seed, lead, order in p.blocks(seeds):
        tasks = g.paired_35b._workload(seed)[1][-1]
        ids = [tokenizer.apply_chat_template([{"content": t.prompt}]) for t in tasks]
        runs = []
        for i, arm in enumerate(p.ORDERS[order]):
            n = seed * 100 + 10 * lead + order * 6 + i
            first, decode = p.FACTORS.get(arm, (0, 0))
            before = [[1, 10], [3, 12] if first else [11, 21]]
            after = [[25, 35], [27, 37] if decode else [36, 46]]
            if arm in p.CONTROL:
                after = [[25, 50]] * 2
            calls = [
                [[s * n, e * n] for s, e in pair]
                for pair in zip(before, after, strict=True)
            ]
            runs.append(
                {
                    "arm": arm,
                    "calls": calls[::-1] if lead else calls,
                    "tokens": [[a[0], 0] for a in ids],
                    "ns": (after[-1][1] + 1) * n,
                }
            )
        rows.append(
            {
                "seed": seed,
                "lead": lead,
                "order": order,
                "prompts": sha(encode(ids)),
                "runs": runs,
            }
        )
    return (
        encode(
            {
                "rows": rows,
                "native": native,
                "cores": [0, 1],
                "model": g.probe.MODEL,
                **p.DENY,
            }
        )
        + b"\n"
    )


def dataset():
    return [g.grade(fixture(s), s, native, Tokenizer()) for s in p.STAGES]


def test_replay_one_sweep_and_durable_precommit(tmp_path):
    memory = Memory(tmp_path / "m")
    parent = memory.append("test", {}, {})
    args = (
        memory,
        {"sources": study.sources(), "native": native},
        parent,
        {},
        Tokenizer(),
    )

    def collect(i):
        assert len(list(memory.entries(kind="lanes." + study.NAMES[i]))) == 1
        return fixture(p.STAGES[i])

    first = study._sequence(*args, producer=collect)
    assert first == study._sequence(
        *args, producer=lambda i: pytest.fail("double start")
    )
    assert first["review"]["all"]["correct"] == 384 and not first["review"]["adopt"]
    assert memory.verify()["entries"] == 5
    with pytest.raises(ValueError, match="journal"):
        study._sequence(memory, {**args[1], "native": {}}, *args[2:])


def test_crash_spends_the_sweep(tmp_path):
    memory = Memory(tmp_path / "m")
    parent = memory.append("test", {}, {})
    args = (
        memory,
        {"sources": study.sources(), "native": native},
        parent,
        {},
        Tokenizer(),
    )
    with pytest.raises(TimeoutError):
        study._sequence(*args, producer=lambda i: (_ for _ in ()).throw(TimeoutError()))
    with pytest.raises(ValueError, match="spent"):
        study._sequence(*args, producer=lambda i: pytest.fail("retry"))


@pytest.mark.parametrize(
    "defect",
    [
        "missing",
        "answer",
        "overlap",
        "control",
        "thread",
        "seed",
        "cores",
        "bad_order",
        "short",
    ],
)
def test_corrupt_trials(defect):
    data = json.loads(fixture(p.TRAIN))
    row = data["rows"][0]
    a, b, x = row["runs"][:3]
    if defect == "missing":
        row["runs"].pop()
    if defect == "answer":
        b["tokens"][0][0] = b["tokens"][1][0]
    if defect == "overlap":
        b["calls"][1][0] = [b["calls"][0][0][1] + 1, b["calls"][0][0][1] + 2]
    if defect == "control":
        x["calls"] = a["calls"]
    if defect == "thread":
        a["calls"][1][1][0] += 1
    if defect == "seed":
        row["seed"] = p.TEST[0]
    if defect == "cores":
        data["cores"] = [0, 0]
    if defect == "bad_order":
        row["order"] = False
    if defect == "short":
        b["tokens"][1].pop()

    def parse():
        cells = g.grade(encode(data) + b"\n", p.TRAIN, native, Tokenizer())
        g.validate(cells, p.TRAIN)
        return cells

    if defect in ("answer", "overlap"):
        assert (
            "answer" if defect == "answer" else "unobserved_parallelism"
        ) in parse()[0]["comparisons"]["B"]["losses"]
    else:
        with pytest.raises(ValueError):
            parse()


def test_holdout_meta_selection_and_search():
    train, val, test = dataset()
    commit = m.precommit(train)
    selection = m.select(train, val, commit)
    forged = deepcopy(selection)
    forged["predictions"][0]["P"]["clean"] = 0.99
    with pytest.raises(ValueError, match="frozen"):
        m.evaluate(train, val, test, commit, forged)
    with pytest.raises(ValueError, match="seeds"):
        m.select(train, test, commit)
    res = m.evaluate(train, val, test, commit, selection)
    search = res["search"]
    assert search["charged_ns"] == 100_000_000_000
    for name in ("dream", "grid", "random", "coordinate"):
        records = [r for r in search["paths"] if r["method"] == name]
        assert len(records) == 32
        assert all(
            len(set(t["path"])) == 3 and t["path"][0] == r["opening"]
            for r in records
            for t in r["paths"]
        )
        assert (
            search["summary"][name]["curve"][0]
            == search["summary"]["random"]["curve"][0]
        )
    test[-1]["arms"]["X"]["clock"]["elapsed"] = m.CHARGE + 1
    with pytest.raises(ValueError, match="ceiling"):
        m.contest(test, selection["queue"])


def test_both_controls_and_noncausal_timing():
    arms = dataset()[0][0]["arms"]
    arms["A"]["clock"]["first26"] = arms["B"]["clock"]["first26"] + 1
    arms["X"]["clock"]["first26"] = arms["B"]["clock"]["first26"] - 1
    assert "first26" in g.contrast(arms, "B")["losses"]
    arms["B"]["overlap_ns"][0] = 0
    assert "unobserved_parallelism" in g.contrast(arms, "B")["losses"]
