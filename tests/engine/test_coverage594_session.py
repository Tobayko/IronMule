"""Challenge the isolated CPU session protocol; these are synthetic unit inputs."""

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_coverage594_session as control


def fixture():
    item = {
        "index": 0,
        "ordinal": 0,
        "kind": "single",
        "order": "1" * 64,
        "widths": [0],
        "vectors": "2" * 64,
        "size": 100,
        "ctas": 8,
        "words": 0,
        "bytes": 8 * (748 + 16 * 1049),
        "carries": "3" * 64,
        "answers": sha(b""),
        "stdout": "4" * 64,
    }
    session = {
        "seed": "5" * 64,
        "binary": "6" * 64,
        "views": control.codes.trace.ir.PINS,
    }
    first = {
        space + "-namespace": j + 123
        for j, space in enumerate(sorted(control.NAMESPACES))
    }
    monitor = encode({"child-pid": 1, **first}) + b'\n{"exit-code":0}\n'
    claim = control.permit(
        item, session["seed"], session["views"], session["binary"], 20
    )
    step = {
        "elapsed_ns": 9,
        "argv": control.ARGS,
        "monitor": sha(monitor),
        "tag": claim["tag"],
        "children": [],
        "status": 0,
        "stdout": item["stdout"],
        "stderr": sha(b""),
    }
    result = {
        "step": step,
        "ticket": sha(encode(claim)),
        "end": 31,
        "answers": item["answers"],
        "words": 0,
        "carries": item["carries"],
        "device": False,
    }
    return item, session, claim, result, monitor


def test_resealed_wrong_output_unknown_execution_and_duplicate_worker():
    item, session, claim, result, monitor = fixture()
    seen = set()
    assert control.verify(item, session, claim, result, monitor, 19, seen) == 31
    with pytest.raises(ValueError):
        control.verify(item, session, claim, result, monitor, 19, seen)
    for result_patch in (
        {"end": 28},
        {"words": False},
        {"device": True},
        {"carries": "0" * 64},
        {"active": True},
    ):
        with pytest.raises(ValueError):
            control.verify(
                item, session, claim, result | result_patch, monitor, 19, set()
            )
    for codes in (
        {"stdout": "0" * 64},
        {"elapsed_ns": 13},
        {"children": [5]},
        {"status": 1},
        {"stderr": "0" * 64},
    ):
        with pytest.raises(ValueError):
            control.verify(
                item,
                session,
                claim,
                result | {"step": result["step"] | codes},
                monitor,
                19,
                set(),
            )
    for changed in (
        monitor.replace(b'"child-pid":1', b'"child-pid":1,"child-pid":1'),
        monitor.replace(b'"net-namespace"', b'"host-namespace"'),
        monitor.replace(b'"exit-code":0', b'"exit-code":1'),
    ):
        with pytest.raises(ValueError):
            control.verify(
                item,
                session,
                claim,
                result | {"step": result["step"] | {"monitor": sha(changed)}},
                changed,
                19,
                set(),
            )


def test_stop_on_partial_or_late_receipt_and_tampered_launch_order():
    item, session, claim, result, monitor = fixture()
    groups = [[item | {"ordinal": j, "index": j}] for j in range(159)]
    paths = {
        "covered594-000.json",
        "cover594a0000.monitor",
        "started-cover594a0000.json",
        "checked-cover594a0000.json",
    }
    assert control.prefix(paths, groups) == 1
    assert control.prefix(set(), groups) == 0
    for invalid in [paths - {p} for p in paths] + [
        paths | {"covered594-002.json"},
        paths | {"started-cover594a0001.json"},
    ]:
        with pytest.raises(ValueError):
            control.prefix(invalid, groups)
    for bad in (
        {"ordinal": 1},
        {"vectors": "0" * 64},
        {"kind": "pair"},
        {"words": 0.0},
        {"widths": [1]},
    ):
        with pytest.raises(ValueError):
            control.verify(item | bad, session, claim, result, monitor, 19, set())
    with pytest.raises(ValueError):
        control.verify(item, session, claim, result, monitor, 20, set())
