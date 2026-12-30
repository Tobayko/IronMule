"""Readiness cannot authorize a timing or leak private failure details."""

import json
from types import SimpleNamespace

import pytest

from lab.portable_gpu import dream_startup320 as s
from lab.portable_gpu import dream_trial317 as spec
from lab.portable_gpu import dream_trial321 as replay

CHALLENGE = "9a" * 32
EXAMPLE = b"private handle or device path"


def message():
    return s._encode(
        s._bound(CHALLENGE, s.w.XZ), "init", ["driver", "cuInit", 304], None
    )


def test_driver_diagnostics_are_closed_and_bound_to_the_exact_archive():
    out = message()
    verdict = s.failure(CHALLENGE, 1, out, b"")
    assert verdict["issue"] == ["driver", "cuInit", 304]
    assert (
        not verdict["adopt"]
        and not verdict["qualified"]
        and not verdict["root_cause_confirmed"]
    )
    assert (
        verdict["training_labels"] == verdict["max_retries"] == 0
        and verdict["timings"] is None
    )
    with pytest.raises(ValueError):
        s.failure(CHALLENGE, 1, out, b"", archive="aa" * 32)
    for rc, raw, err in [
        (True, out, b""),
        (0, out, b""),
        (-9, out, b""),
        (1, out, b"extra"),
        (1, b"ready\n", b""),
        (1, out[:-1], b""),
        (1, out.replace(b"{", b'{"phase":"init",'), b""),
        (1, b"a" * (s.LIMIT + 1), b""),
    ]:
        with pytest.raises(ValueError):
            s.failure(CHALLENGE, rc, raw, err)
    original = json.loads(out)
    for fields in (
        {"launches": 1},
        {"success": 0},
        {"measured": True},
        {"unknown": None},
        {"binding": "00" * 32},
        {"phase": "seal"},
        {"phase": "other"},
        {"cleanup": ["other", None, None]},
        {"issue": ["driver", "cuMemcpyDtoH_v2", 304]},
        {"issue": ["driver", "cuInit", True]},
        {"issue": ["driver", "cuInit", 0]},
        {"issue": ["driver", "cuInit", 10000]},
        {"issue": ["os", "cuInit", None]},
    ):
        with pytest.raises(ValueError):
            s.failure(CHALLENGE, 1, s.d.encode(original | fields) + b"\n", b"")


def test_only_exact_driver_failures_survive_redaction():
    for value in (
        "cuInit failed with ０１",
        "cuInit failed with -9",
        "cuInit failed with 0304",
        "cuInit failed with 304" + EXAMPLE.decode(),
        "cuOther failed with 304",
        EXAMPLE.decode(),
    ):
        assert s.error(RuntimeError(value), "init") == ["other", None, None]
    assert s.error(OSError(EXAMPLE), "init") == ["os", None, None]
    assert s.error(ValueError(EXAMPLE), "inputs") == ["check", None, None]


def test_probe_cannot_skip_filters_or_hide_a_second_close_fault(monkeypatch):
    # No system calls or device. Verify lifecycle edges for success, abort and interruption.
    calls = []
    bad = set()

    def step(tag):
        calls.append(tag)
        if tag in bad:
            raise OSError(EXAMPLE)

    class Device:
        def __init__(self):
            step("init")

        def load(self, name, cube, meta):
            assert name == "routed" and cube == 1 and meta == 2
            step("load")

        def allocation(self, tag, raw):
            assert tag == "sentinel" and raw == bytes(4096)
            step("allocate")

        def validate(self, full):
            assert full is True
            step("sentinel")

        def close(self):
            step("close")

    def images():
        step("images")
        return {"routed": 2}, {"routed": 1}

    monkeypatch.setattr(
        s,
        "os",
        SimpleNamespace(getuid=lambda: 65534, getgid=lambda: 65534, getgroups=list),
    )
    monkeypatch.setattr(
        s,
        "w",
        SimpleNamespace(
            XZ=s.w.XZ,
            SPEC=s.w.SPEC,
            jail=SimpleNamespace(
                start=lambda: step("isolate"), seal=lambda: step("seal")
            ),
            inputs=lambda: step("inputs"),
            images=images,
            driver=SimpleNamespace(Driver=Device),
        ),
    )
    order = list(s.PHASES)
    assert s.probe(CHALLENGE) == (0, b"ready\n") and calls == order
    for i, phase in enumerate(order):
        calls.clear()
        bad = {phase, "close"}
        rc, out = s.probe(CHALLENGE)
        assert EXAMPLE not in out
        failure = s.failure(CHALLENGE, rc, out, b"")
        assert failure["phase"] == phase
        attempted_close = phase in ("load", "allocate", "seal", "sentinel")
        assert calls == order[: i + 1] + (["close"] if attempted_close else [])
        assert bool(failure["cleanup"]) == attempted_close
    s.os.getgroups = lambda: [1]
    calls.clear()
    with pytest.raises(ValueError):
        s.probe(CHALLENGE)
    assert not calls


def test_ambiguous_or_missing_signatures_cannot_name_a_driver_error():
    probe = {
        "stdout": replay.EMPTY,
        "stderr": "e4" * 32,
        "diagnostic_bytes": 518,
        "rc": 1,
    }
    item = {"code": 304, "bytes": 518, "stderr": probe["stderr"]}
    for samples in (
        [],
        [item, item],
        [item, dict(item, code=999)],
        [dict(item, bytes=514)],
    ):
        result = replay.classify(probe, samples)
        assert result["driver_error"] is result["fault"] is None
        assert result["next"] == "preserve_ambiguity"
        assert not result["retry"] and not result["performance_training_labels"]
    with pytest.raises(ValueError):
        replay.classify(dict(probe, rc=0), [item])


def test_candidate_bindings_pin_every_source_and_only_change_the_inventory_check():
    for name in spec.BASE:
        spec.original(name)
    with pytest.raises(ValueError):
        spec.binding(b"{}")
    _, original = spec.original("286")
    moved = spec._assign(original, "MODULES", repr("7d" * 32))
    assert spec._logic(original) == spec._logic(moved)
    assert spec._logic(original) != spec._logic(
        moved.replace("b[0] < a[0]", "b[0] <= a[0]")
    )
