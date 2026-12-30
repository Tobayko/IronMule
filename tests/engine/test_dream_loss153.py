"""Loss reports, matched counts, nested layers and source identity are independent."""

from copy import deepcopy

import pytest

from lab.portable_gpu import dream_edges155 as edges
from lab.portable_gpu import dream_loss153 as history
from lab.portable_gpu import dream_loss156_memory as memory
from lab.portable_gpu import dream_sdk154 as sdk
from lab.portable_gpu import dream_sim155 as sim

HEADER = b"iron_profile kernels=3 gpu_ms=1.000 groups=2 dropped=0 bad_timestamps=0 parse_errors=0 allocation_failures=0\n"
LOG = HEADER + b"iron_profile 0.500 ms 1 calls a\niron_profile 0.500 ms 2 calls b\n"


def test_repeated_names_or_missing_groups_cannot_certify_totals():
    assert history.parse(LOG) == {"a": 1, "b": 2}
    for bad in [
        LOG.replace(b"calls b", b"calls a"),
        LOG.replace(b"2 calls", b"1 calls"),
        LOG.replace(b"dropped=0", b"dropped=2"),
        HEADER,
    ]:
        with pytest.raises(ValueError):
            history.parse(bad)


def test_native_extractor_refuses_untrusted_inputs_without_running(tmp_path):
    with pytest.raises(ValueError, match="missing wheel"):
        sdk.exercise(tmp_path)
    (tmp_path / next(iter(sdk.WHEELS))).write_bytes(b"fake")
    with pytest.raises(ValueError, match="unknown wheel"):
        sdk.exercise(tmp_path)


@pytest.mark.parametrize(
    "key",
    ["lost_records", "lost-events", "lostEventCount", "Record Loss", "buffer_overflow"],
)
def test_explicit_loss_cannot_hide_behind_key_spelling_or_a_boolean(key):
    assert edges.fields([(key, 0)]) == {key: 0}
    for value in (1, False, "0", None):
        with pytest.raises(ValueError, match="loss"):
            edges.fields([(key, value)])


def launch(c, driver=False, tid=7, pid=11):
    return {
        "cat": "cuda_driver" if driver else "cuda_runtime",
        "name": "cuLaunchKernel" if driver else "cudaLaunchKernel",
        "ts": 1,
        "dur": 1,
        "ph": "X",
        "tid": tid,
        "pid": pid,
        "args": {"correlation": c},
    }


def body(nested, offset=0):
    a, b = 1 + offset, 2 + offset
    events = [launch(a), launch(b), launch((a, b)[nested], True)]
    hosts, names = edges._edges(events)
    stamp, probe, counts = edges.marker(
        [[3000, 30, a, 1, 7], [4000, 30, b, 1, 7]],
        0,
        5000,
        hosts,
        names,
        {a: "first", b: "second"},
    )
    assert not hosts and not names
    return {"body": [stamp], "probe": [probe], "counts": dict(counts)}


def passes():
    result = []
    for i, role in enumerate(edges.bias.SCHEDULE):
        item = body(0, 100 * i)
        if role == "B":
            item["probe"] = [edges.cov.stamp(["one"])]
            item["counts"]["cuda_runtime"] += 1
        result.append(item)
    return result


def test_rekeying_correlations_keeps_positions_but_equal_totals_do_not():
    rows = passes()
    assert sim.compare(rows)["event_loss_excluded"] is False
    for i in range(6):
        altered = deepcopy(rows)
        other = body(1)
        assert other["counts"] == rows[0]["counts"]
        altered[i]["body"] = other["body"]
        with pytest.raises(ValueError, match="underlying launch API"):
            sim.compare(altered)


def test_probe_disagreement_only_compared_between_the_two_armed_runs():
    rows = passes()
    rows[3]["probe"] = [edges.cov.stamp(["another"])]
    with pytest.raises(ValueError, match="probe launch API"):
        sim.compare(rows)


def test_shared_missing_layer_is_not_a_completeness_claim():
    rows = passes()
    for r in rows:
        r["body"] = [edges.cov.stamp(["runtime", "runtime"])]
        r["counts"]["cuda_runtime"] += r["counts"].pop("nested")
    assert sim.compare(rows)["event_loss_excluded"] is False


def test_cannot_join_different_processes_or_threads():
    for field in ("tid", "pid"):
        driver = launch(1, True)
        driver[field] += 1
        hosts, details = edges._edges([launch(1), driver])
        with pytest.raises(ValueError, match="process|driver"):
            edges.marker([[3000, 30, 1, 1, 7]], 0, 5000, hosts, details, {1: "a"})


def test_no_retry_after_failed_comparison_or_completed_series():
    rows = passes()
    a = edges.Series()
    a.add(0, "A", rows[0])
    with pytest.raises(ValueError, match="API order"):
        a.add(0, "A", rows[0])
    with pytest.raises(ValueError, match="closed"):
        a.add(1, "B", rows[1])
    b = edges.Series()
    for i, row in enumerate(rows):
        b.add(i, edges.bias.SCHEDULE[i], row)
    assert b.finish()["event_loss_excluded"] is False
    with pytest.raises(ValueError, match="incomplete"):
        b.finish()


def test_unbound_observation_is_not_training_data():
    with pytest.raises(ValueError, match="unbound"):
        memory.reconcile({})
    with pytest.raises(ValueError, match="foreign"):
        memory.next_probe(None, None, memory.INPUTS, "old")
