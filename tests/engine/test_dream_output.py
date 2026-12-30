"""Contracts for the reciprocal CPU intervention and the fixed prior."""

import ctypes as C
from copy import deepcopy
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from lab.portable_gpu import dream_output_review as review

a = review.audit
p = a.panel
m = review.prior
D = "0" * 64
E = "1" * 64


def prior_changes():
    return [["copy", i, j, 1, 0, True] for i, j in product(range(2), repeat=2)] + [
        ["mixed", 0, j, 0, 0, False] for j in (0, 1)
    ]


def test_repeated_partners_are_not_independent_and_folds_are_disjoint():
    fit = m.learn(prior_changes())
    assert fit["unique"] == 8 and fit["changes"] == 3
    assert fit["chosen"] == "both" and fit["validation"]["both"] == ["7/36"] * 2
    assert fit["scores"]["both"] == ["1/4", "3/4", "1/2", "1/4"]
    assert fit["probe_stream"] == {"copy": 1, "mixed": 0}
    labels = {k: k[2] == 0 for k in m.KEYS}
    assert m.risk(labels, "pooled", ("copy", 0), 0) == Fraction(1, 6)
    assert m.risk(labels, "both", ("copy", 0), 1) == Fraction(2, 3)


@pytest.mark.parametrize(
    "bad", ["duplicate", "missing_partner", "continuation", "wrong_length"]
)
def test_unfit_evidence_never_generates_a_ranking(bad):
    changes = prior_changes()
    if bad == "duplicate":
        changes.append(changes[0])
    elif bad == "missing_partner":
        changes.pop()
    elif bad == "continuation":
        changes[0][-2] = 1
    else:
        changes[-1][-1] = True
    with pytest.raises(ValueError):
        m.learn(changes)


def test_one_failed_holdout_beats_an_attractive_mean():
    f = m.learn(prior_changes())
    # One anomalous copy on fold one. Mean loss improves but fold one loses.
    labels = {(w, s, i): (w == "copy" and s == 1 and i == 0) for w, s, i in m.KEYS}
    scored = review.transfer(labels, f)
    assert Fraction(scored["means"]["both"]) < Fraction(scored["means"]["pooled"])
    assert not scored["passed"] and not review.transfer(None, f)["eligible"]


@pytest.mark.parametrize("swap", [True, False])
def test_complementary_rows_keep_a_full_continuation(swap):
    both = list(p.schedule("mixed", "adaptive", swap))
    assert both[0][1:] == (2, [25, 51])
    for s, k in enumerate(p.NARROW):
        first, last = p.schedule("mixed", k, swap)
        assert first[0] == both[0][0]
        assert first[1:] == (2, [25 + 26 * (s ^ swap)])
        assert last == both[1] == ([(0, int(swap), 26, 29)], 0, [28])
    for group, policy, selection in p.schedule("mixed", "wide", swap):
        assert len(group) == 1 and not policy
        assert selection == ([28] if group[0][2] else [24, 25])


def test_serial_never_uses_changed_geometry():
    calls = list(p.schedule("mixed", "serial", True))
    assert calls == [([(1, 0, 0, 26)], 0, [25]), ([(0, 1, 0, 55)], 0, [54])]
    assert [len(list(p.jobs(b))) for b in (False, True)] == [84, 156]
    with pytest.raises(ValueError):
        list(p.schedule("mixed", "split", False))


def test_observation_rejects_bad_stride_nonfinite_and_wrong_operation():
    t = a.trace.prior.t.Tensor()
    v = np.ones((2, 256), dtype="<f4")
    t.data = v.ctypes.data
    t.ne[:] = [256, 2, 1, 1]
    t.nb[:] = [4, 1024, 2048, 2048]
    spec = a.trace.HEAD["ffn_moe_logits-3"]
    old = a.trace.observe(t, "MUL_MAT", spec, 2)
    v[-1, 0] = np.inf
    assert np.isfinite(old).all()
    with pytest.raises(ValueError, match="nonfinite"):
        a.trace.observe(t, "MUL_MAT", spec, 2)
    v[-1, 0] = 0
    with pytest.raises(ValueError, match="node"):
        a.trace.observe(t, "MUL", spec, 2)
    t.nb[1] = C.sizeof(C.c_float)
    with pytest.raises(ValueError, match="node"):
        a.trace.observe(t, "MUL_MAT", spec, 2)


def call(digest):
    return {
        "trace": {
            "edge": dict.fromkeys(a.early.BOUNDARY + a.early.CACHE, D),
            "all": dict.fromkeys(a.trace.FULL, D),
            "last": dict.fromkeys(a.trace.FULL, D),
            "layers": [{"stage": dict.fromkeys(a.early.CHECKS, D)} for _ in range(3)],
            "head": {**dict.fromkeys(a.trace.HEAD, D), "result_output": digest}
            if digest
            else None,
        },
        "output": [digest, D] if digest else None,
        "spare": None,
    }


def controls():
    return {
        arm: [
            {
                "calls": [
                    call(
                        None
                        if arm == p.NARROW[1 - s]
                        else E
                        if arm in ("wide", "adaptive")
                        else D
                    )
                ],
                "decode": [[D, D]] * 2,
            }
            for s in (0, 1)
        ]
        for arm in ("ref", "adaptive", "wide", "only0", "only1", "joint", "serial")
    }


def test_missing_head_and_silent_logits_substitution_never_match():
    c = call(None)
    a.check_trace(c["trace"], None)
    with pytest.raises(ValueError):
        a.check_trace(c["trace"], [D, D])
    c = call(E)
    with pytest.raises(ValueError):
        a.check_trace(c["trace"], [D, D])
    with pytest.raises(ValueError):
        a.check_trace(c["trace"], None)
    with pytest.raises(ValueError):
        a.ends({"calls": [call(None)]})


def evaluate(family):
    results = [a.compare(family, s) for s in (0, 1)]
    cases = [
        {"key": list(key), "stable": True, "slots": [results, deepcopy(results)]}
        for key in m.KEYS
    ]
    return cases, m.learn(prior_changes())


def test_reciprocal_path_requires_both_directions_and_earlier_state():
    family = controls()
    cases, forecast = evaluate(family)
    result = review.summary(cases, forecast, [])
    assert (
        result["reciprocal"] and result["next_test"] == "isolate_vocabulary_projection"
    )
    assert result["counts_first_placement"]["argmax_change"] == 0
    assert not any(review.lesson(result)[k] for k in review.study.p.plan.DENY)
    family["wide"][0]["calls"][0]["trace"]["head"]["result_norm"] = E
    assert not review.summary(*evaluate(family), [])["reciprocal"]


@pytest.mark.parametrize(
    "which", ["earlier", "sibling", "decode", "swap", "partner", "no_change"]
)
def test_false_explanations_fail_closed(which):
    family = controls()
    if which == "earlier":
        family["adaptive"][0]["calls"][0]["trace"]["all"]["Qcur-3"] = E
    if which == "sibling":
        family["only1"][0]["calls"][0]["trace"]["edge"][a.early.CACHE[0]] = E
    if which == "decode":
        family["only0"][1]["decode"][1] = [E, E]
    if which == "no_change":
        for arm in ("wide", "adaptive"):
            family[arm] = deepcopy(family["ref"])
    cases, fit = evaluate(family)
    if which == "swap":
        cases[-1]["slots"][1][1]["different"] = False
    effects = [["copy", 0, 1, "wide", 0]] if which == "partner" else []
    report = review.summary(cases, fit, effects)
    if which in ("swap", "partner"):
        assert not report["search"] and not report["transfer"]["eligible"]
    assert (
        not report["reciprocal"]
        and not review.lesson(report)["retain_grouping_for_retest"]
    )


def test_uniform_budget_counts_each_pair_once():
    rows = [
        {"repair": i == 3, "different": True, "narrow_changes": i >= 2}
        for i in range(4)
    ]
    scores = review.coverage(rows, 1)
    assert scores["budget"] == 2
    assert (
        len(scores["random"]) == 6 and sum(x["repair"] for x in scores["random"]) == 3
    )
    assert (
        scores["achieved"]["grid"]["repair"]
        == scores["achieved"]["dream"]["repair"]
        == 1
    )
    assert scores["achieved"]["coordinate"]["repair"] == 0
