"""Exercise chain, process and payback boundaries without launching a worker."""

from copy import deepcopy

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_period_payback as model

audit = model.journal


def _chain(kinds, times, depth=2):
    prior = audit.CONTRACT
    log = bytearray()
    for i, (kind, tick) in enumerate(zip(kinds, times, strict=True)):
        line = (
            encode(
                {
                    "depth": depth,
                    "prior": prior,
                    "index": i,
                    "kind": kind,
                    "t": tick,
                    "body": {"trial": i},
                }
            )
            + b"\n"
        )
        log.extend(line)
        prior = sha(line)
    return bytes(log), prior


def test_reject_torn_wrong_depth_duplicate_unordered_and_unsealed_logs():
    good = ("start", "invocation", "measured", "end")
    times = (2, 3, 7, 9)
    raw, seal = _chain(good, times)
    assert [r[0] for r in audit.events(raw, 2, audit.CONTRACT, seal)] == list(good)
    for broken, digest in [
        (raw[:-1], seal),
        (raw + raw, seal),
        (raw.replace(b'"trial":0', b'"trial":1'), seal),
        (raw, sha(raw)),
        (raw.replace(b'"trial":3', b'"trial":3,"trial":3'), seal),
        _chain(good, times, 1),
        _chain(good, (2, 3, 3, 9)),
        _chain(good[:-1], times[:-1]),
        _chain(("start", "technical_failure", "end"), times[:3]),
    ]:
        with pytest.raises(ValueError):
            audit.events(broken, 2, audit.CONTRACT, digest)


def _ticket(label, pid, clock):
    data = {"child-pid": pid}
    data.update(
        {
            k + "-namespace": i + 1000
            for i, k in enumerate(audit.workers.machine.NAMESPACES)
        }
    )
    monitor = encode(data) + b'\n{"exit-code":0}\n'
    tag = "qwen725x1" + label
    code, payload, answer = [sha((label + k).encode()) for k in ("ir", "in", "answer")]
    step = {
        "tag": tag,
        "children": [],
        "status": 0,
        "stdout": answer,
        "stderr": sha(b""),
        "argv": sha(encode(["/bin198/host", "probe"])),
        "elapsed_ns": 2,
        "monitor": sha(monitor),
    }
    return (
        {
            "start": clock,
            "end": clock + 3,
            "label": label,
            "payload": payload,
            "code": code,
            "monitor": monitor.decode(),
            "step": step,
        },
        (label, tag, code, payload, answer),
    )


def test_two_clean_exits_are_required_in_order_inside_the_interval():
    left, first = _ticket("reader", 123, 8)
    right, second = _ticket("control", 124, 13)
    expected = [first, second]
    seen = set()
    assert audit.pair([left, right], expected, 7, 17, seen) == {
        "reader": 2,
        "control": 2,
    }
    assert seen == {123, 124}
    for receipts, start, stop, spent in (
        ([left], 7, 17, set()),
        ([right, left], 7, 17, set()),
        ([left, right], 8, 17, set()),
        ([left, right], 7, 16, set()),
        ([left, right], 7, 17, seen),
        ([left, _ticket("control", 123, 13)[0]], 7, 17, set()),
    ):
        before = spent.copy()
        with pytest.raises(ValueError):
            audit.pair(receipts, expected, start, stop, spent)
        assert before == spent
    for where, field, value in (
        ("step", "status", 1),
        ("step", "status", False),
        ("step", "elapsed_ns", 4),
        ("step", "argv", sha(b"other command")),
        ("step", "stdout", first[-1]),
        ("step", "stderr", sha(b"sanitizer")),
        ("step", "children", [9]),
        ("arm", "code", first[2]),
        ("arm", "payload", first[3]),
        ("arm", "start", 11),
        ("arm", "label", "reader"),
        ("arm", "monitor", ""),
    ):
        changed = deepcopy(right)
        (changed if where == "arm" else changed["step"])[field] = value
        spent = set()
        with pytest.raises(ValueError):
            audit.pair([left, changed], expected, 7, 17, spent)
        assert not spent


def test_occupancy_and_alignment_cannot_be_substituted_for_residency():
    table = model.aligned_pairs()
    assert table[False][0][0] > table[False][1][0]
    for n in (17, 18, 19):
        # Three layers each reuse one resident expert n times.
        h = [0] * 17
        h[1] = n
        outcome = model.traffic([h] * 3, [[n, 3]], table, slots=768)
        assert outcome["touched_net"] == 3 * (n - 18) * 4096
        assert outcome["all_net"] < 0
        assert outcome["hindsight_upper_sectors"] == max(0, outcome["touched_net"])
        assert outcome["break_even"] == (3 if n == 18 else 0)
    for invalid in ([[19, 4]], [[19, 1], [19, 2]], [[True, 57]], [[0, 1], [19, 3]]):
        with pytest.raises(ValueError):
            model.traffic([h] * 3, invalid, table, slots=768)
