"""Cross-scope substitution and monitor reuse must fail even with a recomputed ticket."""

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_period681_audit as audit


def test_observation_pins_wire_direction_job_chain_and_protection_bits():
    status = (
        encode(
            {
                "child-pid": 17,
                **{
                    k + "-namespace": i + 1
                    for i, k in enumerate(sorted(audit.machine.NAMESPACES))
                },
            }
        )
        + b'\n{"exit-code":0}\n'
    )
    pair = audit.native.program.period.choices()[:2]
    tag, q, r = next(audit.native.jobs(pair, audit.native.old.synthetic(), -1))
    task = audit.native.signature(q, r)
    binary = sha(b"worker")
    chain = sha(b"chain")
    args = (tag, 0, task, binary, chain)
    claim = audit.authorize(*args, 10)
    step = {
        "argv": audit.machine.ARGS,
        "tag": tag,
        "elapsed_ns": 2,
        "status": 0,
        "children": [],
        "stdout": task["output"],
        "stderr": audit.EMPTY,
        "monitor": sha(status),
    }
    close = {
        "approval": audit.identity(claim),
        "step": step,
        "match": True,
        "size": len(r),
        "t": 13,
    }
    pid, link, t = audit.observe(*args, 8, set(), claim, close, status)
    assert (pid, link, t) == (17, audit.identity([chain, claim, close]), 13)
    for patch in (
        {"tag": tag[:-1] + "1"},
        {"ordinal": False},
        {"program": sha(b"else")},
        {"grant": True},
        {"task": task | {"inputs": sha(r)}},
        {"parent": sha(b"other")},
        {"t": 8},
        {"device": True},
    ):
        altered = claim | patch
        with pytest.raises(ValueError):
            audit.observe(
                *args,
                8,
                set(),
                altered,
                close | {"approval": audit.identity(altered)},
                status,
            )
    for patch in (
        {"t": 11},
        {"match": 1},
        {"step": step | {"status": False}},
        {"step": step | {"elapsed_ns": True}},
        {"step": step | {"stdout": sha(q)}},
        {"size": len(r) + 1},
    ):
        with pytest.raises(ValueError):
            audit.observe(*args, 8, set(), claim, close | patch, status)
    with pytest.raises(ValueError):
        audit.observe(*args, 8, {17}, claim, close, status)
    with pytest.raises(ValueError):
        audit.observe(*args, 8, set(), claim, close, status * 2)


def test_unique_entry_points_and_no_extra_global_destination_in_scratch_build():
    pair = audit.native.program.period.choices()[:2]
    labels = [audit.native.program.label(p, r) for p in pair for r in (False, True)]
    lines = [f"_ZL{len(k)}{k}Ph:" for k in labels] + [
        "\t.comm\t_ZL3src,7077888,128",
        "\tcall __ubsan_handle_add_overflow",
    ]
    fixture = "\n".join(lines).encode()
    assert audit.assembly(fixture, pair) == labels
    for changed in (
        fixture.split(b"\n", 1)[1],
        fixture.replace(b"128", b"64"),
        fixture + b"\n.comm\tsecond,7077888,128",
        fixture + b"\n" + lines[0].encode(),
        fixture.replace(b"__ubsan_handle", b"plain"),
    ):
        with pytest.raises(ValueError):
            audit.assembly(changed, pair)
    tags = audit.order(pair)
    assert (
        len(set(tags)) == 542
        and tags[4] == "cycle681p001x0r1"
        and tags[8] == "cycle681p002x1r0"
    )
