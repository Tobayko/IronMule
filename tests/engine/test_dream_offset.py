"""Exercise only chronology and accounting. No service performance estimate."""

import copy

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_offset_check as check

SIZES = (55, 26, 31, 26, 55, 30, 31, 35, 55, 26, 31, 27, 30, 27, 31, 55)


def example(first=7):
    n = len(SIZES)
    lag = 30
    start = 100
    order, pattern = check.layout(SIZES, first)
    t = start + 40
    calls = []
    times = {"first": [0] * n, "finish": [0] * n}
    admit = None
    for prefill, slots in pattern:
        if prefill and min(slots) >= first and admit is None:
            admit = t - 4
        calls.append(
            {
                "marks": [t, t + 5, t + 40, t + 43, t + 45],
                "window": [t + 10, t + 35, t, t + 20],
                "rows": sum(SIZES[order[s]] for s in slots) if prefill else len(slots),
                "slots": slots,
                "ops": [],
                "prefill": prefill,
            }
        )
        for i, s in enumerate(slots):
            times["first" if prefill else "finish"][order[s]] = t + 47 + i
        t += 80
    answers = [[i, i + 1] for i in range(n)]
    hashes = [sha(str(x).encode()) for x in range(n * 2)]
    events = [
        [
            c["prefill"],
            c["rows"],
            c["slots"],
            [answers[order[k]][0 if c["prefill"] else 1] for k in c["slots"]],
        ]
        for c in calls
    ]
    return {
        **times,
        "events": sha(encode(events)),
        "tokens": sha(encode(answers)),
        "logits": sha(encode(hashes)),
        "answers": answers,
        "distributions": hashes,
        "arrivals": [start] * first + [start + lag] * (n - first),
        "run": [start, t + 30],
        "process": [1, t * 2],
        "order": order,
        "calls": calls,
        "returns": [start + 2, admit + 1, t - 94, t + 12, t + 16],
        "by_client": [sha(encode(pair)) for pair in answers],
        "polls": [
            [start + 1, 16, 0, 0],
            [admit, 16 - first, n - first, first],
            [t - 95, 16 - (n - first), 0, n],
            [t + 11, 16, 0, n],
            [t + 15, 16, 0, n],
        ],
    }


@pytest.mark.parametrize("first", [2, 7, 10])
def test_staggered_requests_are_charged_from_release_not_from_admission(first):
    doc = example(first)
    result = check.measure(doc, SIZES, first, 30, False)
    assert result["ns"]["wall"] == doc["run"][1] - 100
    for i, parts in enumerate(result["first_parts"]):
        assert sum(parts) == doc["first"][i] - 100 - 30 * (i >= first)
        assert parts[0] == (doc["polls"][1][0] - 130 if i >= first else 0)
    assert result["ns"]["finish"] == max(
        t - a for t, a in zip(doc["finish"], doc["arrivals"], strict=True)
    )
    assert (
        sum(result["work"][x] for x in ("prefill", "decode", "checks", "outer"))
        == result["ns"]["wall"]
    )
    assert sum(t[3] for t in result["first_parts"]) > result["work"]["native"] - 50


def test_late_singletons_do_not_get_rotated_like_the_first_cohort():
    sizes = (61, 29, 39, 62, 20, 71, 22, 22)
    order, items = check.layout(sizes, 3)
    assert order == [1, 2, 0, 4, 6, 7, 3, 5]
    assert items == [
        (True, [1]),
        (True, [2]),
        (True, [0]),
        (True, [4, 5]),
        (True, [3]),
        (True, [6]),
        (True, [7]),
        (False, [0, 1, 2]),
        (False, [3, 4, 5, 6, 7]),
    ]


def test_reject_backdated_arrival_replayed_poll_wrong_occupancy_or_missing_decode():
    original = example()
    for change in (
        lambda d: d["arrivals"].__setitem__(12, d["polls"][1][0]),
        lambda d: d["polls"][1].__setitem__(1, 16),
        lambda d: d["returns"].pop(),
        lambda d: d["returns"].__setitem__(0, d["calls"][0]["marks"][0] + 1),
        lambda d: d["by_client"].pop(),
        lambda d: d["answers"].reverse(),
        lambda d: d["answers"][0].__setitem__(1, False),
        lambda d: d["distributions"].reverse(),
        lambda d: d.__setitem__("events", d["tokens"]),
        lambda d: d["polls"][1].__setitem__(3, 6),
        lambda d: d["polls"].insert(1, [135, 16, 0, 0]),
        lambda d: d["polls"].pop(),
        lambda d: d["polls"][4].__setitem__(0, d["polls"][3][0]),
        lambda d: d["first"].__setitem__(0, 130),
        lambda d: d["calls"][-1]["slots"].pop(),
        lambda d: d["calls"][0]["window"].__setitem__(1, d["calls"][1]["marks"][0]),
        lambda d: d["finish"].__setitem__(2, d["finish"][-1]),
    ):
        row = copy.deepcopy(original)
        change(row)
        with pytest.raises(ValueError):
            check.measure(row, SIZES, 7, 30, False)


def test_a_release_inside_native_work_counts_only_the_suffix_once():
    from lab.portable_gpu import dream_offset_ledger as ledger

    doc = example()
    # Synthetic availability ten units into the first actual native span.
    delta = doc["calls"][0]["window"][0] + 10 - doc["run"][0]
    doc["arrivals"][7:] = [doc["run"][0] + delta] * 9
    result = ledger.account(doc, SIZES, 7, delta, False)
    first_calls = [c for c in doc["calls"] if c["prefill"] and min(c["slots"]) < 7]
    duration = doc["run"][1] - doc["run"][0]
    assert sum(result["wall"].values()) == duration
    assert result["wall"]["callback"] == 5
    assert result["wall"]["prefill"] == sum(c["prefill"] * 25 for c in doc["calls"])
    assert result["caller_cpu_in_native"] == len(doc["calls"]) * 20
    assert result["process_cpu"] == doc["process"][1] - doc["process"][0]
    for i, job in enumerate(result["clients"]):
        assert job["first"]["own_prefill"] == job["remaining"]["own_decode"] == 25
        assert job["first"]["own_decode"] == job["remaining"]["own_prefill"] == 0
        assert job["native_until_admission_ns"] == (
            25 * len(first_calls) - 10 if i >= 7 else 0
        )
        assert (
            job["first"]["other_prefill"]
            == job["native_until_admission_ns"] + job["native_in_queue_ns"]
        )
        assert (
            sum(job["first"].values()) + sum(job["remaining"].values())
            == doc["finish"][i] - doc["arrivals"][i]
        )
    assert (
        sum(x["first"]["own_prefill"] for x in result["clients"])
        > result["wall"]["prefill"]
    )
