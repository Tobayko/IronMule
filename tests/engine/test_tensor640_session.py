"""Challenge the isolated CPU session protocol; these are synthetic unit inputs."""

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_tensor640_session as control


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
        "bytes": 8 * (748 + 16 * 1028),
        "carries": "3" * 64,
        "answers": sha(b""),
        "stdout": "4" * 64,
    }
    session = {
        "seed": "5" * 64,
        "binary": control.fore.BINARY,
        "start": 12,
        "order": "8" * 64,
        "grant": False,
        "service": False,
        "device": False,
        "views": control.fore.ir.PINS,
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
        "argv": control.previous.ARGS,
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
        "covered640-000.json",
        "trace640a0000.monitor",
        "started-trace640a0000.json",
        "checked-trace640a0000.json",
    }
    assert control.prefix(paths, groups) == 1
    assert control.prefix(set(), groups) == 0
    for invalid in [paths - {p} for p in paths] + [
        paths | {"covered640-002.json"},
        paths | {"started-trace640a0001.json"},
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


def test_foreign_binary_reversed_authority_and_cross_path_substitution():
    item, session, claim, result, monitor = fixture()
    for change in (
        {"binary": "6" * 64},
        {"start": 20},
        {"device": True},
        {"service": True},
        {"grant": True},
        {"views": session["views"] | {"single": session["views"]["fold"]}},
    ):
        with pytest.raises(ValueError):
            control.verify(item, session | change, claim, result, monitor, 19, set())
    for i in (-1, 4188, True, 0.0):
        with pytest.raises(ValueError):
            control.tag(i)
    for n in range(17):
        kind = "fold" if n in (1, 2) else "pair" if n > 8 else "single"
        ctas = 8 * (1 + int(n > 8))
        total = ctas * (748 + 16 * control.fore.ir.VIEW[kind]) + 4096 * n
        size = 100 + (1179648 + 2304 * n if n else 0)
        record = item | {
            "kind": kind,
            "ctas": ctas,
            "words": 1024 * n,
            "widths": [n],
            "size": size,
            "bytes": total,
        }
        control.sizes(record)
        for k in ("pair", "single", "fold"):
            if k != kind:
                with pytest.raises(ValueError):
                    control.sizes(record | {"kind": k})
