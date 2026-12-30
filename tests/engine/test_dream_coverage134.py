"""False matches that a compact matrix-only profile cannot exclude."""

from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import pytest

from ironmule._experience_store import encode
from lab.portable_gpu import dream_coverage134 as cov
from lab.portable_gpu import dream_loader133 as loader
from lab.portable_gpu import dream_sim135 as sim

LABEL = "equal-pair"
REF = {
    "width": 8,
    "full_shapes": [{"prompt": 110, "logits": 2, "decode": 0} for _ in range(2)],
    "reference": [{"correct": True}],
    "prompt_sha256": "a" * 64,
}
MATRIX = (
    "void mul_mat_q<(ggml_type)12, 8, false, (ggml_prec)30, true, false>(sim)",
    [366, 8, 1],
    [32, 8, 1],
)
TEMPLATES = {"110/2": [("ordinary", [3, 2, 1], [32, 1, 1]), *([MATRIX] * 39)]}
CAT = {
    "sequences": {"110/2": cov.stamp([cov.sha(encode(v)) for v in TEMPLATES["110/2"]])}
}
SCOPE, INPUTS = sim.fixture(LABEL, REF)


def trial(i=0):
    return sim.trial(SCOPE, LABEL, REF, INPUTS, i, TEMPLATES)


def project(events, wall, i=0):
    bound = sim.bias.ticket(SCOPE, LABEL, REF, INPUTS, i)
    return cov.project(events, REF, LABEL, bound, wall, CAT)[2]


def test_archive_and_loader_may_not_accept_substitutions(tmp_path):
    with pytest.raises(ValueError, match="archive"):
        cov.inventory(b"lookalike", b"reference")
    with pytest.raises(ValueError, match="incomplete stack"):
        loader.audit({}, tmp_path / "work")
    assert not (tmp_path / "work").exists()
    assert loader.expected()["slots"] == sum(map(len, loader.SLOTS.values()))
    targets = {
        key: i + 1
        for i, key in enumerate(k for names in loader.EXPORTS.values() for k in names)
    }
    edges = {(lib, k): targets[k] for lib, names in loader.SLOTS.items() for k in names}
    loader._validate(targets, edges)
    for edge in edges:
        with pytest.raises(ValueError, match="different call target"):
            loader._validate(targets, {**edges, edge: targets["llama_decode"]})


def test_filtering_used_to_hide_extra_launch():
    _, events, wall, _ = trial()
    original = sim.bias.project(events)
    assert project(events, wall)["checked"] == 80
    extra = deepcopy(events[1])
    extra["args"]["correlation"] = 99001
    events.append(extra)
    assert sim.bias.project(events) == original
    with pytest.raises(ValueError, match="orphan"):
        project(events, wall)


def test_same_lost_pair_in_all_six_passes_is_not_sufficient_agreement():
    def damaged():
        for i in range(6):
            role, events, wall, packets = trial(i)
            del events[1:3]
            with pytest.raises(ValueError, match="unmatched prompt"):
                project(events, wall, i)
            yield role, sim.compact(REF, INPUTS, events, wall), packets

    assert (
        len(sim.bias.compare(SCOPE, LABEL, REF, INPUTS, damaged())["differences"]) == 8
    )


def test_individual_durations_hide_an_inconsistent_clock_offset():
    _, events, wall, packets = trial()
    wall[1][1:] = [v + 1 for v in wall[1][1:]]
    record = sim.compact(REF, INPUTS, events, wall)
    bound = sim.bias.ticket(SCOPE, LABEL, REF, INPUTS, 0)
    sim.bias.verify_pass(REF, LABEL, bound, False, record, packets, 0)
    with pytest.raises(ValueError, match="offset"):
        project(events, wall)


def test_two_api_levels_are_one_launch_only_when_nested():
    _, events, wall, _ = trial()
    driver = {**events[1], "cat": "cuda_driver", "name": "cuLaunchKernel"}
    events.append(driver)
    assert project(events, wall)["launches"] == {"nested": 1, "cuda_runtime": 79}
    driver["tid"] += 1
    with pytest.raises(ValueError, match="ambiguous"):
        project(events, wall)
    del events[1]
    assert project(events, wall)["launches"] == {"cuda_driver": 1, "cuda_runtime": 79}


def test_wrong_marker_unknown_api_missing_host_and_partial_export():
    _, events, wall, _ = trial()
    first = events[1]
    for changes, reason in (
        ({"ts": first["ts"] + sim.GAP}, "different launch marker"),
        ({"name": "cuGraphLaunch"}, "unsupported launch"),
        ({"ph": "B"}, "unsupported launch"),
        ({"cat": "other"}, "without launch"),
    ):
        with pytest.raises(ValueError, match=reason):
            project([events[0], {**first, **changes}, *events[2:]], wall)
    events[2]["ph"] = "i"
    with pytest.raises(ValueError, match="partial"):
        project(events, wall)


def test_unknown_loss_and_duplicate_json_keys_are_rejected():
    for k in ("dropped", "droppedEvents", "records_dropped", "lost events", "overflow"):
        for bad in (1, "0", None, False):
            with pytest.raises(ValueError, match="reported trace loss"):
                cov._pairs([(k, bad)])
        assert cov._pairs([(k, 0)]) == {k: 0}
    with pytest.raises(ValueError, match="duplicate"):
        cov._pairs([("ts", 0), ("ts", 1)])


def test_export_is_retained_before_cleanup_and_needs_independent_seal(
    tmp_path, monkeypatch
):
    # This fixture substitutes a tiny *reference* only inside this test.
    monkeypatch.setattr(cov.routes, "_reference", lambda _: {"waves": {LABEL: REF}})
    monkeypatch.setattr(cov, "CATALOG", cov.sha(encode(CAT)))
    role, events, wall, packets = trial()
    payload = encode(sim.compact(REF, INPUTS, events, wall))
    data = encode({"traceEvents": events})

    def retain(i, r, raw, record, frames):
        assert r == role and raw == data
        return cov.receipt(SCOPE, LABEL, i, raw, record, frames)

    session = SimpleNamespace(export_chrome_trace=lambda path: path.write_bytes(data))
    profiler = SimpleNamespace(
        profile=lambda **kw: nullcontext(session),
        ProfilerActivity=None,
        record_function=nullcontext,
    )
    torch = SimpleNamespace(cuda=None, profiler=profiler)
    for accepted in (False, True):
        capture = cov.Capture(
            SCOPE, LABEL, b"", encode(CAT), retain if accepted else lambda *_: "bad"
        )
        with capture.attach(torch).profiler.profile() as prof:
            pass
        path = tmp_path / "trace.json"
        prof.export_chrome_trace(path)
        path.unlink()
        if accepted:
            assert capture.save(0, role, payload, packets) == sim.bias.seal(
                SCOPE, LABEL, 0, payload, packets
            )
            assert capture.proofs[0]["event_loss_excluded"] is False
            with pytest.raises(ValueError, match="order"):
                capture.save(0, role, payload, packets)
        else:
            with pytest.raises(ValueError, match="unsealed"):
                capture.save(0, role, payload, packets)
            assert not capture.proofs
            with pytest.raises(ValueError, match="closed"):
                capture.save(0, role, payload, packets)
