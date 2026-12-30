"""Can a dropped order, re-labelled answer or forged veto distort training?"""

from copy import deepcopy

import pytest
from test_paired_watch import archive  # noqa: F401

from lab.portable_gpu import paired_watch, reduction_session
from lab.portable_gpu import performance_observation as obs


def test_points_follow_both_controls_and_old_gates(archive):  # noqa: F811
    v = reduction_session.watch(archive)
    before = deepcopy(v)
    r = obs.replay(archive, v)
    assert r["identity"] and r["answers"] == 636 and v == before
    assert len(set(obs.AXES)) == len(r["gain"]) == 84 and all(g > 0 for g in r["gain"])
    assert [k for k, m in zip(obs.AXES, r["tested"], strict=True) if not m] == [
        f"{o}/mixed/{m}" for o in obs.pm.ORDERS for m in obs.protocol.HIGHER
    ]
    assert r["pareto"]["front"] == ["trial"] and not r["permission"]
    assert r["metrics"]["A,B,AA"]["mixed"]["B"]["service"] == [obs.POLICY, 47.5, 95]
    assert r["metrics"]["B,A,AA"]["mixed.pair"]["B"]["requests"] == 2
    assert r["metrics"]["A,B,AA"]["mixed.head"]["B"]["requests"] == 16
    assert "metrics" not in obs.compact(r)
    for k in ("gain", "veto", "one", "wave", "answer"):
        changed, verdict = deepcopy(archive), deepcopy(v)
        if k == "gain":
            verdict["rounds"][0]["performance"]["2"]["output_tps"]["relative_gain"] += (
                0.01
            )
        if k == "veto":
            verdict.update(passed=False, status="veto")
        if k == "one":
            changed["rounds"].pop()
        if k == "wave":
            changed["rounds"][1]["arms"][0]["result"]["copy_waves"].reverse()
        if k == "answer":
            changed["rounds"][0]["arms"][1]["result"]["quality_waves"][0]["requests"][
                0
            ]["answer"] = "forged"
        with pytest.raises(ValueError):
            obs.replay(changed, verdict)


def test_identity_failure_and_numeric_veto_stay_separate(archive):  # noqa: F811
    row = archive["rounds"][1]["arms"][0]["result"]["quality_waves"][1]["requests"][0]
    row["ttft_ms"] = 75
    v = paired_watch.judge(archive)
    r = obs.replay(archive, v)
    assert r["status"] == "veto" and r["identity"]
    assert r["gain"][obs.AXES.index("B,A,AA/mixed/ttft_p95_ms")] < 0 < r["gain"][0]
    assert r["pareto"]["front"] == ["parent", "trial"] and r["reasons"] == v["reasons"]
    assert r["metrics"]["B,A,AA"]["mixed"]["B"]["good_requests"] == 17
    row["prompt_tokens"] += 1
    row["total_tokens"] += 1
    r = obs.replay(archive, paired_watch.judge(archive))
    assert (
        r["status"] == "veto"
        and not r["identity"]
        and r["pareto"]["excluded"] == {"trial": ["quality"]}
    )
