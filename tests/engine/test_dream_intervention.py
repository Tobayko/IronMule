"""Synthetic clock/corruption challenges. No CUDA execution, approval or score."""

from pathlib import Path

import pytest

from lab.portable_gpu import dream_intervention as plan
from lab.portable_gpu import dream_intervention_review as judge

d = plan.stock
fixture = Path(plan.__file__).parent / "results/q4k-expert-dispatch-20261230.json"


def test_held_out_ranks_reconstruct_the_plan_and_only_the_cpu_receipt():
    proof = fixture.with_name("q4k-expert-boundary-20261230.json").read_bytes()
    assert (
        d.digest(proof)
        == "5219b8f9fc5a06e224fa35e61711bf3f42c2b1e050ef9a3d3071f5132954ad8d"
    )
    x = plan.original.strict(proof)
    assert x["simulation_only"] and not any(x[k] for k in ("gpu", "g2", "service"))
    assert x["manifest"] == plan.MANIFEST and x["checker"] == plan.SYMBOLS
    assert (x["initial"], x["sealed"]) == (plan.original.FIRST, plan.original.FINAL)
    manifest = plan.read_plan(fixture.read_bytes())
    for i in range(8, 16):
        data, _, ranks, _, _ = plan.dispatch.vectors.panel(i, None)
        packets, policy = plan.descriptors(i, ranks, data[1], data[2])
        assert policy == manifest["panels"][i]["policies"]
        for name, row in policy.items():
            raw = packets[row["alias"]]
            assert raw == plan.dispatch.prepare(ranks, name)
        with pytest.raises(ValueError, match="different control"):
            plan.descriptors(i, ranks, data[1], data[2][:-1] + b"\x01")
    with pytest.raises(ValueError):
        judge.replay(proof, "cb" * 32, fixture.read_bytes(), {}, elapsed_ns=10**9)


def trial():
    plan_doc = plan.read_plan(fixture.read_bytes())
    panels = []
    elapsed = 0
    for i in range(len(d.LENGTHS)):
        first = d.digest(d.encode(i))
        panel = {
            "i": i,
            "position": "finished",
            "reference": d.digest(d.encode(["oracle", i])),
            "warm": [[key, first] for key in (*plan.ARMS, "routed")],
            "windows": [],
        }
        for r, arm, order in plan.blocks(i):
            rows = []
            for leg in order:
                slot = arm if leg == "B" else "routed"
                ns = 95000 if leg == "B" else 100000
                wall = ns + 9000
                elapsed += wall
                rows.append([slot, ns, wall, first])
            panel["windows"].append([r, arm, order, rows])
        panels.append(panel)
    return panels, elapsed, plan_doc


def test_all_windows_are_checked_and_aliases_do_not_predict_a_gain():
    panels, wall, contract = trial()
    assert plan.WINDOWS == 5280 and plan.LAUNCHES == 42368
    assert contract["allocated_bytes"] == 349985280
    assert [
        len({v["alias"] for v in x["policies"].values()}) for x in contract["panels"]
    ] == [3, 3, 3, 3, 5, 5, 5, 5, 3, 3, 5, 3, 5, 3, 5, 5]
    # Give a label-only repeat a very favorable reading on a short panel.
    for r, arm, order, rows in panels[0]["windows"]:
        if arm == "pair":
            rows[order.index("B")][1:3] = [9000, 11000]
    result = judge.summarize(panels, wall, contract)
    assert not result["accepted"] and not result["g2"] and not result["service"]
    assert sum(len(s["comparisons"]) for s in result["scores"].values()) == 640
    assert len(result["contrasts"]) == 64
    for row in result["contrasts"]:
        if row["i"] == 0:
            assert row["interaction_ppm"] is None
            repeat = row["changes"][1]
            assert repeat["from"] == "legacy" and repeat["to"] == "pair"
            assert repeat["repeat_ppm"] < -800000 and repeat["effect_ppm"] is None
        if row["i"] == 5:
            assert row["interaction_ppm"] == 0


def test_last_held_out_host_tail_alone_vetoes_a_favorable_device_result():
    panels, wall, contract = trial()
    _, arm, order, block = panels[-1]["windows"][-1]
    block[order.index("B")][2] = 109001
    result = judge.summarize(panels, wall + 5001, contract)
    selected = result["scores"][arm]
    assert not selected["all_checks"]
    failed = [x for x in selected["comparisons"] if not x["pass"]]
    assert [(x["i"], x["clock"], x["order"], x["control"]) for x in failed] == [
        (15, "wall", order, 0),
        (15, "wall", order, 1),
    ]
    assert all(v["candidate_ns"] == [104000, 109001, 109001] for v in failed)


def test_incomplete_or_reassigned_clocks_and_images_are_refused():
    panels, wall, contract = trial()
    last = panels[-1]["windows"][-1]
    row = last[-1][-1]
    for container, pos, change in [
        (last, 0, False),
        (last, 1, "legacy" if last[1] != "legacy" else "native"),
        (last, 2, "BAA" if last[2] == "ABA" else "ABA"),
        (row, 0, "narrow"),
        (row, 1, False),
        (row, 1, 210000),
        (row, 2, 0),
        (row, 3, panels[2]["warm"][0][1]),
        (panels[5]["warm"][1], 1, "b" * 64),
        (contract["panels"][4]["policies"]["pair"], "alias", "legacy"),
        (contract["images"], "columns", contract["images"]["routed"]),
        (contract, "service", True),
    ]:
        before = container[pos]
        container[pos] = change
        with pytest.raises(ValueError):
            judge.observations(panels, wall, contract)
        container[pos] = before
    with pytest.raises(ValueError):
        judge.observations(panels, wall - 1, contract)
    panels[-1]["windows"].pop()
    with pytest.raises(ValueError):
        judge.observations(panels, wall, contract)
