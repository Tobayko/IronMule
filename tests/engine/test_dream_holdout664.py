"""Require both orders, intact final partial bundle, carry-aware routes and CPU worker custody."""

import json
from copy import deepcopy

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_holdout663_cost as cost
from lab.portable_gpu import dream_holdout664_proof as proof


def fixture():
    chunks = []
    for i in range(13):
        j, n, _ = proof.layout(i * 6)
        chunks.append(
            {
                "offset": j,
                "length": n,
                "input": sha(encode(i)),
                "plain": sha(encode([i, "a"])),
                "tagged": sha(encode([i, "b"])),
            }
        )
    book = {"programs": proof.PROGRAMS, "cpu": proof.CPU, "t": 1, "chunks": chunks}
    start = {"start": 2, "book": sha(encode(book))}
    digest = sha(encode(start))
    logs = []
    for i in range(78):
        request = proof.expected(chunks[i // 6], i, digest, 3 + i * 8)
        ns = {k + "-namespace": j + 3 for j, k in enumerate(proof.original.NS)}
        line = json.dumps(ns | {"child-pid": 900 + i}) + '\n{"exit-code":0}\n'
        stage = {
            "tag": proof.tag(i),
            "argv": sha(encode(proof.ARGS)),
            "status": 0,
            "children": [],
            "monitor": sha(line.encode()),
            "stdout": request["expected"],
            "stderr": sha(b""),
            "elapsed_ns": 5,
        }
        record = {
            "claim": request,
            "finished": request["t"] + 6,
            "step": stage,
            "monitor": line,
        }
        digest = sha(encode([digest, record]))
        logs.append(record)
    end = {
        "end": 640,
        "parent": sha(encode(start)),
        "chain": digest,
        "workers": 78,
        "observed_layers": 666,
        "device": False,
        "grant": False,
        "service": False,
    }
    return book, start, logs, end


def test_time_orders_and_final_three_layers_never_optional():
    book, start, logs, end = fixture()
    assert proof.verify(book, start, logs, end)["elapsed_ns"] == {
        "plain": 260,
        "tagged": 130,
    }
    assert [proof.layout(x) for x in range(72, 78)] == [
        (108, 3, k) for k in ("plain", "tagged", "plain", "tagged", "plain", "plain")
    ]
    for index in range(78):
        bad = deepcopy(logs)
        bad[index]["step"]["stdout"] = sha(b"wrong mode")
        with pytest.raises(ValueError):
            proof.verify(book, start, bad, end)
    for bad in (logs[:-6], logs[6:] + logs[:6], logs[:-1] + logs[:1], logs[::-1]):
        with pytest.raises(ValueError):
            proof.verify(book, start, bad, end)
    changed = deepcopy(book)
    changed["chunks"][-1]["length"] = 9
    with pytest.raises(ValueError):
        proof.verify(changed, start, logs, end)


def test_same_histogram_does_not_authorize_another_permutation():
    tokens = bytes(range(8)) + bytes(range(7, -1, -1)) + bytes(range(8, 16))
    swap = tokens[8:16] + tokens[:8] + tokens[16:]
    assert cost.MACHINE.permutation(tokens)[1] == cost.MACHINE.permutation(swap)[1]
    for k in ("plain", "tagged"):
        out = cost._answer(k, tokens)
        assert cost.active.audit(k, tokens, out)["ids"] == sha(tokens)
        with pytest.raises(ValueError):
            cost.active.audit(k, swap, out)
        for pos in (0, -1, len(out) // 2):
            fail = bytearray(out)
            fail[pos] ^= 1
            with pytest.raises(ValueError):
                cost.active.audit(k, tokens, bytes(fail))
