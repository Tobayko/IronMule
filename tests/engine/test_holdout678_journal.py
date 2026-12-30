"""Prevent a reader observation from being reassigned to a new run or boot."""

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_holdout678_journal as log


def _trial():
    h = sha(b"trial")
    ready = log.session(h, sha(b"domain"), 10)
    job = dict(
        scope=log.batch.STUDY,
        index=0,
        ordinal=0,
        kind="fold",
        widths=[1, 2, 3, 4],
        ctas=32,
        words=10240,
        size=4742008,
        bytes=472960,
        **{k: sha(k.encode()) for k in log.batch.HASHES},
    )
    stamp = {
        "jobs": [job],
        "proof": {"index": 0, "words": job["words"], "expected": sha(b"all-values")},
    }
    report = (
        encode(
            {
                "child-pid": 120,
                **{
                    k + "-namespace": i + 1
                    for i, k in enumerate(sorted(log.machine.NAMESPACES))
                },
            }
        )
        + b'\n{"exit-code":0}\n'
    )
    entry = log.opening(ready, stamp, h, 11)
    link = log.fingerprint(entry)
    permit = log.permit(job, ready, link, 12)
    step = {
        "argv": log.machine.ARGS,
        "tag": permit["tag"],
        "elapsed_ns": 1,
        "status": 0,
        "children": [],
        "stdout": job["stdout"],
        "stderr": log.machine.EMPTY,
        "monitor": sha(report),
    }
    reply = log.close(permit, job, step, 14)
    data = b"".join(encode(v) + b"\n" for v in (entry, permit, reply))
    marker = log.seal(
        stamp,
        stamp["proof"]["expected"],
        data,
        log.fingerprint([link, permit, reply]),
        1,
        15,
    )
    return stamp, ready, h, 10, set(), data, marker, [report]


def test_resealed_interruption_or_exchanged_execution_environment_rejects():
    trial = _trial()
    _, ready, _, _, _, data, marker, reports = trial
    assert log.layer(*trial) == (log.fingerprint(marker), 15, {120})
    for changes in (
        {"domain": sha(b"different boot")},
        {"binary": sha(b"different worker")},
        {"start": 9},
        {"device": True},
        {"performance": 1},
        {"service": True},
        {"views": ready["views"] | {"pair": ready["views"]["fold"]}},
    ):
        with pytest.raises(ValueError):
            log.layer(trial[0], ready | changes, *trial[2:])
    for half in (b"", data[:1], data[: len(data) // 2], data[:-1], data + data):
        with pytest.raises(ValueError):
            log.layer(*trial[:5], half, marker | {"trace": sha(half)}, reports)
    for position, replacement in (
        (2, sha(b"parent")),
        (3, 11),
        (4, {120}),
        (6, marker | {"end": 14}),
        (7, [b"truncated"]),
    ):
        bad = list(trial)
        bad[position] = replacement
        with pytest.raises(ValueError):
            log.layer(*bad)


def test_changed_reply_cannot_be_repaired_by_resealing_parent_hashes():
    trial = _trial()
    stamp, ready, _, _, _, data, _, reports = trial
    entry, permit, reply = log.events(data, 1)
    job = stamp["jobs"][0]
    for delta in (
        {"stdout": sha(b"partial")},
        {"elapsed_ns": 3},
        {"status": 1},
        {"children": [5]},
        {"monitor": sha(b"another")},
        {"tag": "unseen678v0001"},
    ):
        new = log.close(permit, job, reply["step"] | delta, reply["end"])
        workers = set()
        with pytest.raises(ValueError):
            log.verify(
                job, ready, permit, new, reports[0], log.fingerprint(entry), 11, workers
            )
        assert not workers
