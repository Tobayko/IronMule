"""CPU replay of the second request's dispatch timing and legacy FIFO evidence."""

import copy

import pytest
from test_wide_lead_evidence import _drained_event

from ironmule import arrival_policy, layout_policy, mixed_policy, wave_policy
from lab.portable_gpu import arrival_watch, wave_watch

SCOPE = {"runtime": {"arrival_policy": arrival_policy.DRAIN, "stream_dispatch": arrival_policy.NATIVE_FIRST,
                     "group_equal_prompts": True, "mixed_lead": mixed_policy.SPLIT,
                     "mixed_cuda": layout_policy.SHORT_CUDA, "mixed_policy": mixed_policy.VERSION,
                     "wave_policy": wave_policy.VERSION, "prefill_rendezvous": wave_watch.PAIR_RENDEZVOUS,
                     "dual_dispatch": arrival_policy.DUAL}}
PLAN = {"gather": 0, "gather_map": [0] * 8, "layout": {"short_bits": [0, 1, 2], "dual": True}}
DRAIN_PLAN = dict(PLAN, burst=1, gather=2, gather_map=[0, 2, 0, 0, 0, 0, 0, 0])


def _snapshot(rows):
    return {"arrivals": {"version": arrival_policy.DRAIN, "groups": len(rows), "events": rows,
                         "covered": sum(r["depth"] + r["joined"] + r["drained"] + r["streamed"] for r in rows),
                         "drain_checks": sum(r["scan_us"] is not None for r in rows),
                         "drained": sum(r["drained"] for r in rows)},
            "admission": {"waits": sum(r["limit_ms"] > 0 for r in rows), "joins": sum(r["joined"] for r in rows)}}


def _paired_drain():
    row = _drained_event()
    row["dispatch"].update(consumers=5, second_us=995)
    return row


def _streamed(*, streamed=1, frame=80, second=100):
    return {"depth": 1, "capacity": 16, "limit_ms": 0, "waited_us": 0, "joined": 0,
            "streamed": streamed, "first_us": 60 if streamed else None,
            "scan_us": None, "drain_us": None, "drained": 0, "drain_gaps_us": [],
            "dispatch": {"batch_us": 0, "sent_us": 0, "ready_us": 0, "frame_us": frame,
                         "consumers": 1, "second_us": second}}


def test_v8_dispatch_covers_paid_and_drained_consumers_but_excludes_streaming_joins():
    row = _paired_drain()
    arrival_watch.snapshot(_snapshot([row]), SCOPE, DRAIN_PLAN, 16)
    assert arrival_watch.wave(_snapshot([]), _snapshot([row]), DRAIN_PLAN, 16, 16,
                              elapsed_s=.001, scope=SCOPE) == [3, 2, 60, 1, 16]
    for consumers in (4, 6, 16):
        invalid = copy.deepcopy(row)
        invalid["dispatch"]["consumers"] = consumers
        with pytest.raises(ValueError, match="inconsistent dispatch timeline"):
            arrival_watch.snapshot(_snapshot([invalid]), SCOPE, DRAIN_PLAN, 16)


@pytest.mark.parametrize("second", [None, False, 995.0, -1, 2**53])
def test_v8_requires_a_typed_second_timestamp(second):
    row = _paired_drain()
    if second is None:
        del row["dispatch"]["second_us"]
    else:
        row["dispatch"]["second_us"] = second
    with pytest.raises(ValueError, match="invalid dispatch timing"):
        arrival_watch.snapshot(_snapshot([row]), SCOPE, DRAIN_PLAN, 16)


def test_second_timestamp_accounts_for_singletons_and_streamed_members():
    arrival_watch.snapshot(_snapshot([_streamed(streamed=0, second=0)]), SCOPE, PLAN, 1)
    arrival_watch.snapshot(_snapshot([_streamed(second=80)]), SCOPE, PLAN, 2)
    for row in (_streamed(streamed=0, second=80), _streamed(second=79), _streamed(second=0)):
        with pytest.raises(ValueError, match="inconsistent second request timeline"):
            arrival_watch.snapshot(_snapshot([row]), SCOPE, PLAN, 1 + row["streamed"])


def test_v8_wave_uses_the_second_request_to_measure_disjoint_group_time():
    before = _snapshot([])
    after = _snapshot([_streamed(second=2_250), _streamed(second=2_251)])
    assert arrival_watch.wave(before, after, PLAN, 4, 4, elapsed_s=.0045, scope=SCOPE) is None
    with pytest.raises(ValueError, match="dispatch timeline exceeds the HTTP wave"):
        arrival_watch.wave(before, after, PLAN, 4, 4, elapsed_s=.004499, scope=SCOPE)


def test_per_group_second_timestamp_cannot_borrow_aggregate_rounding_slack():
    before = _snapshot([])
    after = _snapshot([_streamed(second=3_001), _streamed(streamed=0, frame=0, second=0)])
    with pytest.raises(ValueError, match="second request timeline exceeds the HTTP wave"):
        arrival_watch.wave(before, after, PLAN, 3, 3, elapsed_s=.003, scope=SCOPE)


def test_v7_and_g1_keep_their_own_dispatch_shapes():
    legacy = copy.deepcopy(SCOPE)
    del legacy["runtime"]["dual_dispatch"]
    legacy_plan = dict(DRAIN_PLAN, layout={"short_bits": [0, 1, 2]})
    row = _drained_event()
    arrival_watch.snapshot(_snapshot([row]), legacy, legacy_plan, 16)
    row["dispatch"]["second_us"] = 995
    with pytest.raises(ValueError, match="invalid dispatch timing"):
        arrival_watch.snapshot(_snapshot([row]), legacy, legacy_plan, 16)

    control = _streamed()
    timeline = control.pop("dispatch")
    arrival_watch.snapshot(_snapshot([control]), SCOPE, {}, 2)
    control["dispatch"] = timeline
    with pytest.raises(ValueError, match="malformed FIFO observation"):
        arrival_watch.snapshot(_snapshot([control]), SCOPE, {}, 2)
