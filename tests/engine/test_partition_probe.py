"""Show that a grouping contrast has exactly one movable boundary."""

from itertools import product

import pytest

from ironmule import partition_probe as probe
from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_partition_design as oracle
from lab.portable_gpu import dream_partition_worker as worker


def test_each_disagreement_stays_attached_to_one_greedy_input():
    def row(j, token):
        return {
            "input": sha(encode(j)),
            "tokens": [9, token],
            "logits": [sha(encode(9)), sha(encode(token))],
        }

    a = [row(j, j) for j in range(3)]
    b = [row(0, 0), row(1, 4), row(2, 5)]
    assert probe.discordant(a, b) == [
        {"client": 1, "token": 1, "left": 1, "right": 4},
        {"client": 2, "token": 1, "left": 2, "right": 5},
    ]
    for bad in (
        b[::-1],
        b[:2],
        b[:2] + b[:1],
        b[:2] + [dict(b[2], logits=a[2]["logits"])],
        b[:2] + [row(2, True)],
        b[:2] + [row(2, 248320)],
    ):
        with pytest.raises(ValueError):
            probe.discordant(a, bad)


def test_lone_prompts_without_an_eligible_sibling_produce_no_jobs():
    assert not probe.interventions([29, 12, 29, 12], 2, 0, boundary=2)
    assert not probe.interventions([7, 13, 16, 19], 4, 3)
    for args in (
        ([11, 11], 2, False, None),
        ([13, 13, 14], 3, 0, 2),
        ([12] * 7, 3, 4, 4),
        ([4] * 17, 10, 9, 10),
        ([9] * 6, 5, 0, 5),
    ):
        with pytest.raises(ValueError):
            probe.interventions(*args[:3], boundary=args[3])


def test_agenda_matches_an_independent_layout_and_is_not_aliased():
    jobs = list(worker.agenda())
    assert len(jobs) == 40
    oracle.same(jobs, oracle.planned())
    jobs[0][1]["prefill"][0].clear()
    jobs[0][1]["decode"][0].clear()
    oracle.same(jobs[1:], oracle.planned()[1:])


def test_all_eligible_slots_keep_inputs_and_only_one_prefill_boundary_moves():
    for n in range(2, 7):
        for sizes in product((7, 13), repeat=n):
            for first in range(2, n + 1):
                if n - first == 1:
                    continue
                order, calls = oracle.panels.ledger.audit.layout(sizes, first)
                for target in range(n):
                    jobs = probe.interventions(sizes, first, target)
                    cohort = sizes[:first] if target < first else sizes[first:]
                    if cohort.count(sizes[target]) == 1:
                        assert not jobs
                        continue
                    assert len(jobs) in (6, 8)
                    a, b = [j for j in jobs if j["role"] in ("A", "B")][:2]
                    assert (
                        jobs[0]["prefill"]
                        == jobs[-1]["prefill"]
                        == [s for pre, s in calls if pre]
                    )
                    assert (
                        a["decode"] == b["decode"] == [s for pre, s in calls if not pre]
                    )
                    assert a["order"] == b["order"] == order
                    pair = a["pair"]
                    assert pair[1] == pair[0] + 1 and order.index(target) in pair
                    lengths = [sizes[order[k]] for k in pair]
                    assert lengths == [sizes[target]] * 2
                    sa, sb = a["prefill"], b["prefill"]
                    assert [x for group in sa for x in group] == [
                        x for group in sb for x in group
                    ]
                    assert sorted([x for group in sa for x in group]) == list(range(n))
                    if pair in sb:
                        sa, sb = sb, sa
                    assert sa.count(pair) == 1
                    index = sa.index(pair)
                    assert sa[:index] + [[pair[0]], [pair[1]]] + sa[index + 1 :] == sb
