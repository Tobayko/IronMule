"""Predict application time only for the already profiled two-request shape."""

from ironmule._experience_store import encode, sha

from . import dream_joint_cpu as joint
from . import dream_sparse_study as scoring
from .dream_match import need

same = scoring.archive.same
load = scoring.archive.load
DENSE = "5995f7acde8ad318255fc74441c53c32e7ad1532626c84eec51291d5abd28b3e"
SERIES = "232c4c27cde943bc43308f731faac35a4f1b2e05bb4508e4e40dddc179f86bb0"


def estimate(raw):
    need(
        sha(raw["attest338.json"]) == joint.sparse.ir.PROFILE
        and sha(raw["scores342.json"]) == DENSE
        and sha(raw["series352.json"]) == SERIES,
        "unknown training history",
    )
    expert = load(raw, "attest352")
    choice = joint.selection(
        load(raw, "route343"), expert, joint.sparse.ir.ISA | joint.dense.ir.REQUIRES
    )
    same(choice, load(raw, "route353"))
    group = load(raw, "attest338")["groups"]["55"]
    pinned = load(raw, "scores342")
    cell = pinned["traces"][str(choice["matrix"])]["cases"][0]
    need(
        cell["passed"] == cell["n"] == 8 and not pinned["adopt"] and not pinned["g2"],
        "missing dense decision",
    )
    series = load(raw, "series352")
    need(sha(encode(series)) == expert["observations_sha"], "unmatched programs")
    tests = [
        r
        for r in series
        if r["case"] == 0 and r["program"] == choice["small"][r["layer"]]
    ]
    same([v["layer"] for v in tests], list(range(4)))
    exposures = [v for r in tests for v in r["directions"]]
    need(
        len(exposures) == 8 and all(v["won"] for v in exposures),
        "missing eligible experts",
    )
    candidate = sum(v["elapsed"][1] for v in exposures)
    control = sum(min(v["elapsed"][::2]) for v in exposures)
    relative = 1 - candidate / control
    scenarios = group["scenario"]
    matrix = scenarios["dense_2048_8192"]["elapsed_ns"]
    small = scenarios["small"]["elapsed_ns"]
    wall = group["wall_ns"]
    need(
        matrix == group["partition"]["dense_2048_8192"]
        and small == group["down_only"]["small"]
        and 0 < small + matrix < group["prefill_ns"] < wall,
        "overlapping forecast",
    )
    dense_share = matrix / wall
    sparse_share = small / wall
    q = dense_share * cell["saved"]["median"]
    s = sparse_share * relative
    need(0 < q < dense_share and 0 < s < sparse_share, "unbounded prediction")
    return {
        "workload": [55, 55],
        "scope": "two_token_ggml_cpu_cold_engine_four_blocks",
        "from": [joint.sparse.ir.PROFILE, DENSE, SERIES],
        "metric": "1_minus_joint_wall_over_faster_control_wall",
        "capacity": {
            "dense": dense_share,
            "sparse": sparse_share,
            "disjoint": dense_share + sparse_share,
        },
        "isolated": {
            "dense_median": cell["saved"]["median"],
            "small_weighted": relative,
        },
        "prediction": {"off": q + s, "dense": s / (1 - q), "sparse": q / (1 - s)},
        "assumption": "unchanged_remaining_costs_and_no_interaction",
        "measured_gain": None,
        "adopt": False,
        "g2": False,
    }
