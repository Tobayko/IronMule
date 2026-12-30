"""Small protocol fixtures. No generated text or performance claim."""

import json

import pytest

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory
from lab.portable_gpu import dream_take_study as study

g = study.grade
native = {name: sha(encode(name)) for name in study.probe.CPU_LIBS}


class Tokenizer:
    eos_token_ids = (0,)
    n_vocab = 100

    def __init__(self):
        self.by_prompt = {}
        for seed in g.SEEDS:
            tasks = g.paired_35b._workload(seed)[0][13 if seed == 44021 else 0]
            self.by_prompt.update({q.prompt: q.expected for q in tasks})

    def apply_chat_template(self, messages, **kwargs):
        return [1 + list(self.by_prompt).index(messages[0]["content"])] * 149

    def decode(self, ids):
        return list(self.by_prompt.values())[ids[0] - 1]


def fixture():
    tok = Tokenizer()
    files = {}
    for i, (seed, order) in enumerate((s, o) for s in g.SEEDS for o in g.ORDERS):
        rows = []
        for j, d in enumerate(g.WIDTHS):
            for k, arm in enumerate(order):
                times = {"empty": 100, "returned": 200}
                # Small logical clocks, different for every physical arm.
                base = 100_000_000 + 100 * i + 10 * j + k
                ids = [1 + 2 * int(seed == 44117)]
                first = [base]
                done = [base + 1000]
                trace = [{"kind": "first", "item": 0}]
                grouped = arm == "B" and d in (0, 1000)
                if d is not None:
                    insert = 100 + d * 1000
                    removed = insert + 200 if grouped else base + 10
                    times.update(
                        inserted=insert,
                        removed=removed,
                        rendered=removed + 1,
                        ready=removed + 2,
                    )
                    join = {"kind": "join", "width": 1, "retired": []}
                    if grouped:
                        times.update(retry=insert + 10, returned=removed + 3)
                        trace[:0] = [
                            join,
                            {
                                "kind": "pair",
                                "items": [0, 1],
                                "slots": [0, 1],
                                "rows": 298,
                            },
                        ]
                    else:
                        trace.append(join)
                    trace.append({"kind": "first", "item": 1})
                    ids.append(ids[0] + 1)
                    first.append(base + 100)
                    done.append(base + 1200)
                tokens = [[n, 0] for n in ids]
                rows.append(
                    {
                        "arm": arm,
                        "split": 1,
                        "release": "external",
                        "route": None,
                        "lengths": [149] * len(ids),
                        "prompts": [sha(encode([n] * 149)) for n in ids],
                        "outputs": [
                            sha(encode([ts, "stop", tok.decode(ts[:-1])]))
                            for ts in tokens
                        ],
                        "tokens": tokens,
                        "counts": {
                            "calls": int(grouped),
                            "prompts": 2 * grouped,
                            "rows": 298 * grouped,
                        },
                        "trace": trace,
                        "delay_us": d,
                        "elapsed_ns": times,
                        "first_ns": first,
                        "done_ns": done,
                    }
                )
        files[g.FILES[i]] = (
            encode(
                dict(
                    native=native,
                    model=study.probe.MODEL,
                    rows=rows,
                    order=list(order),
                    seed=seed,
                    **study.design.DENY,
                )
            )
            + b"\n"
        )
    return files, tok


def _change(files, update):
    key = g.FILES[0]
    value = json.loads(files[key])
    update(value["rows"])
    files[key] = encode(value) + b"\n"


def test_reconstructed_admissions_and_strict_aggregate():
    files, tok = fixture()
    result = g.review(files, tok, native)
    assert result["outcome"] == "reject"
    assert result["vetoes"]["no_repeatable_delay"] == 1
    assert result["remaining_sweeps"] == 0 and result["correct"] == dict.fromkeys(
        g.ORDERS[0], 36
    )
    assert [r["recovered"] for r in result["delays"]] == [4, 4, 0, 0, 0]
    for k in study.design.DENY:
        assert result[k] is False
    plan = study.forecast.freeze(result["cells"][:5])
    assert len(study.forecast.check(plan, result)["outcomes"]) == 10
    plan["by_delay"][0]["probabilities"]["ttft_lower"] = 0.9
    with pytest.raises(ValueError, match="different CPU forecast"):
        study.forecast.check(plan, result)


@pytest.mark.parametrize(
    "damage",
    [
        "reversed",
        "early",
        "terminal",
        "boundary",
        "alias",
        "counters",
        "doubled",
        "claim",
        "receipt",
        "holdout",
        "shape",
    ],
)
def test_witness_tamper(damage):
    files, tok = fixture()

    def edit(rows):
        if damage == "reversed":
            rows[1]["first_ns"].reverse()
        if damage == "early":
            rows[0]["elapsed_ns"].update(removed=500, rendered=600, ready=700)
        if damage == "terminal":
            rows[0]["done_ns"][0] = rows[0]["first_ns"][0] + 1
        if damage == "boundary":
            rows[1]["elapsed_ns"].update(
                retry=2000100,
                removed=2000200,
                rendered=2000300,
                ready=2000400,
                returned=2000500,
            )
        if damage == "alias":
            rows[2] = {**rows[0], "arm": "AA"}
        if damage == "counters":
            rows[1]["counts"]["rows"] = 297
        if damage == "doubled":
            rows[0]["trace"].append(rows[0]["trace"][-1])
        if damage == "claim":
            rows[2]["outputs"][0] = "a" * 64
        if damage == "receipt":
            rows.pop()
        if damage == "shape":
            rows[0]["lengths"][0] = 149.0

    _change(files, edit)
    if damage == "holdout":
        files[g.FILES[2]] = files[g.FILES[0]]
    with pytest.raises(ValueError):
        g.review(files, tok, native)


def test_late_tokenization_retains_the_job_and_veto():
    files, tok = fixture()

    def edit(rows):
        rows[1]["elapsed_ns"].update(
            retry=2000099,
            removed=2000200,
            rendered=2000300,
            ready=2000400,
            returned=2000500,
        )

    _change(files, edit)
    result = g.review(files, tok, native)
    assert result["correct"]["B"] == 36 and result["vetoes"]["retry_overrun"] == 1
    assert (
        result["cells"][0]["restored"]
        and "retry_overrun" in result["cells"][0]["losses"]
    )


def test_restart_is_read_only_even_when_run_requested(tmp_path, monkeypatch):
    memory = Memory(tmp_path / "mem")
    parent = memory.append("test", {}, {"ok": True})
    files, tok = fixture()
    emitted = []

    def fake(_, programs, commit):
        emitted.append(1)
        commit(files[g.FILES[0]])
        assert list(memory.entries(kind=study.PREDICT))
        return files

    monkeypatch.setattr(study, "_collect", fake)

    def run(host=native):
        return study._study(
            memory, parent, None, host, tok, run=True, receipts=None, pin=None
        )

    before = run()
    assert before == run()
    with pytest.raises(ValueError, match="different CPU study"):
        run({**native, "backend/CPU": "a" * 64})
    assert emitted == [1] and memory.verify()["entries"] == 4


def test_interrupted_sweep_does_not_repeat(tmp_path, monkeypatch):
    memory = Memory(tmp_path / "mem")
    parent = memory.append("test", {}, {"ok": True})

    def fail(*args):
        raise TimeoutError

    monkeypatch.setattr(study, "_collect", fail)

    def run():
        study._study(
            memory, parent, None, native, Tokenizer(), run=True, receipts=None, pin=None
        )

    with pytest.raises(TimeoutError):
        run()
    with pytest.raises(ValueError, match="spent sweep"):
        run()


def test_transfer_bound_to_current_sources_and_receipts(tmp_path):
    files, _tok = fixture()
    for name, value in files.items():
        (tmp_path / name).write_bytes(value)
    meta = study.manifest(study.sources(), files)
    (tmp_path / "manifest.json").write_bytes(meta)
    assert study._transfer(tmp_path, sha(meta), study.sources()) == files
    with pytest.raises(ValueError, match="manifest digest"):
        study._transfer(tmp_path, "a" * 64, study.sources())
    (tmp_path / g.FILES[1]).write_bytes(files[g.FILES[0]])
    with pytest.raises(ValueError, match="worker or receipt"):
        study._transfer(tmp_path, sha(meta), study.sources())


def test_private_worker_seals_first_block_before_other_seed(tmp_path, monkeypatch):
    from types import SimpleNamespace

    files, _ = fixture()
    for key in ["IRONMULE_GGML_BINDINGS", "LLAMA_CPP_LIB_PATH"]:
        monkeypatch.setenv(key, str(tmp_path))
    monkeypatch.setenv("PRIVATE_TEST_CANARY", "do not forward")
    events = []

    def run(cmd, **kwargs):
        env = kwargs["env"]
        assert (
            "PRIVATE_TEST_CANARY" not in env and env["IRONMULE_GGML_GPU_LAYERS"] == "0"
        )
        assert env["CUDA_VISIBLE_DEVICES"] == "-1"
        assert kwargs["timeout"] == 450 and kwargs["check"]
        seed, order = cmd[-2:]
        name = f"{seed}-{order[0]}.json"
        events.append(name)
        return SimpleNamespace(stdout=files[name])

    def commit(raw):
        assert raw == files[g.FILES[0]]
        events.append("predicted")

    monkeypatch.setattr(study.subprocess, "run", run)
    assert study._collect(tmp_path, study.sources(), commit) == files
    assert events == [g.FILES[0], "predicted", *g.FILES[1:]]


def test_bad_streamed_answer_and_control_disagreement_block_all_success():
    files, tok = fixture()

    def change(rows):
        candidate = rows[1]
        other = candidate["tokens"][1]
        candidate["tokens"][0] = other
        candidate["outputs"][0] = candidate["outputs"][1]

    _change(files, change)
    r = g.review(files, tok, native)
    assert r["correct"] == {"A": 36, "B": 35, "AA": 36}
    assert r["vetoes"]["changed_answer"] == r["vetoes"]["accuracy"] == 1
    assert r["outcome"] == "reject" and r["cells"][0]["restored"]


def test_forecast_does_not_train_on_second_order_or_access_target_clock():
    files, tok = fixture()
    result = g.review(files, tok, native)
    plan = study.forecast.freeze(result["cells"][:5])
    before = study.forecast.check(plan, result)
    for c in result["cells"][5:10]:
        c["restored"] = not c["restored"]
    assert study.forecast.check(plan, result) == before
    result["cells"][10]["restored"] = not result["cells"][10]["restored"]
    after = study.forecast.check(plan, result)
    assert after["predictions"] == before["predictions"]
    assert after["brier"]["group_restored"] > before["brier"]["group_restored"]
