"""Model-free violations of the complete-group and strict worker contract."""

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_sparse603_ledger as log


def example():
    job = {
        "row": 0,
        "job": 0,
        "shape": [1, 2],
        "mask": 255,
        "count": 2,
        "input": "0" * 64,
        "output": "1" * 64,
        "order": "2" * 64,
        "answers": "3" * 64,
        "size": 12 + 2 * 1179740 + 3 * 2304,
        "bytes": 98304,
        "words": 24576,
    }
    session = log.session("5" * 64, "a" * 64, "c" * 64, 1)
    ticket = log.ticket(job, session["seed"], session["binary"], 2)
    raw = {
        name + "-namespace": n + 2
        for n, name in enumerate(sorted(log.guard.NAMESPACES))
    }
    raw["child-pid"] = 1
    proof = encode(raw) + b'\n{"exit-code":0}\n'
    response = dict(
        step={
            "argv": sha(encode(["/bin198/host"])),
            "tag": "physical603a000",
            "elapsed_ns": 5,
            "stdout": job["output"],
            "stderr": sha(b""),
            "monitor": sha(proof),
            "children": [],
            "status": 0,
        },
        end=10,
        ticket=sha(encode(ticket)),
        words=job["words"],
        answers=job["answers"],
        **log.INERT,
    )
    return job, session, ticket, response, proof


def test_replay_rejects_binary_substitution_reordered_columns_and_missing_arms():
    job, session, ticket, response, proof = example()
    workers = set()
    assert log.observe(
        job, session, ticket, response, proof, workers, 1
    ) == 10 and workers == {1}
    with pytest.raises(ValueError):
        log.observe(job, session, ticket, response, proof, workers, 1)
    for wrong in (
        job | {"shape": [2, 1]},
        job | {"shape": [3]},
        job | {"job": False},
        job | {"output": job["answers"]},
        job | {"mask": 127},
        job | {"words": 24576.0},
    ):
        with pytest.raises(ValueError):
            log.observe(wrong, session, ticket, response, proof, set(), 1)
    for key in ("seed", "binary"):
        with pytest.raises(ValueError):
            log.observe(
                job, session | {key: "f" * 64}, ticket, response, proof, set(), 1
            )
    for alteration in (
        {"children": [91]},
        {"status": False},
        {"elapsed_ns": 9},
        {"stdout": job["answers"]},
        {"stderr": "2" * 64},
    ):
        corrupt = response | {"step": response["step"] | alteration}
        workers = set()
        with pytest.raises(ValueError):
            log.observe(job, session, ticket, corrupt, proof, workers, 1)
        assert not workers
    for bad in (
        proof[:-1],
        proof + b"\n",
        proof.replace(b'"child-pid":1', b'"child-pid":1,"child-pid":1'),
    ):
        changed = response | {"step": response["step"] | {"monitor": sha(bad)}}
        with pytest.raises(ValueError):
            log.observe(job, session, ticket, changed, bad, set(), 1)


def test_empty_layer_is_a_record_and_incomplete_batches_cannot_be_rerun():
    parts = [[{"job": 0}]] + [[] for _ in range(158)]
    key = log.tag(0)
    files = {
        f"{key}.monitor",
        f"started-{key}.json",
        f"checked-{key}.json",
        "layer603-000.json",
    }
    assert log.prefix(files, parts) == 1
    assert log.prefix(files | {"layer603-001.json"}, parts) == 2
    for missing in files:
        with pytest.raises(ValueError):
            log.prefix(files - {missing}, parts)
    for extra in ("layer603-002.json", key + ".stderr", "started-physical603a001.json"):
        with pytest.raises(ValueError):
            log.prefix(files | {extra}, parts)
