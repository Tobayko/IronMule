"""A small CPU predictor. Fit on one panel only, before seeing either holdout."""

from math import log

from ironmule._experience_store import encode, sha

from . import dream_prompt as plan

need = plan.need
AXES = (
    "leader",
    "follower",
    "leader_done",
    "follower_done",
    "all_first",
    "all_done",
    "elapsed",
)


def clocks(wave):
    jobs = [wave["jobs"][k] for k in wave["order"]]
    start = wave["boundary"]
    return {
        "leader": jobs[6]["ticks"][0] - start,
        "follower": jobs[7]["ticks"][0] - start,
        "leader_done": jobs[6]["finished"] - start,
        "follower_done": jobs[7]["finished"] - start,
        "all_first": max(j["ticks"][0] for j in jobs),
        "all_done": max(j["finished"] for j in jobs),
        "elapsed": wave["elapsed"],
    }


def cells(waves, index):
    by_key = {(w["width"], w["direction"], w["arm"]): clocks(w) for w in waves}
    need(
        len(by_key) == len(waves) == 16
        and all(w["index"] == index and w["arm"] in ("A", "X", "S", "J") for w in waves)
        and all(
            type(v) is int and v > 0 for row in by_key.values() for v in row.values()
        ),
        "stock panel",
    )
    out = {}
    for width in plan.WIDTHS:
        by_arm = {}
        for arm in "SJ":
            trials = []
            for d in (0, 1):
                best = {k: min(by_key[width, d, c][k] for c in "AX") for k in AXES}
                timing = by_key[width, d, arm]
                ratios = {k: timing[k] / best[k] for k in AXES}
                trials.append(
                    {
                        "ratios": ratios,
                        "worst": max(ratios.values()),
                        "clear": max(ratios.values()) <= 1
                        and timing["elapsed"] < best["elapsed"],
                    }
                )
            by_arm[arm] = trials
        out[str(width)] = by_arm
    return out


def fit(rows, design):
    need(
        design["training_panel"] == 0
        and design["shrinkage"] == 0.5
        and design["prior_log_effect"] == 0,
        "predictor drift",
    )
    obs = cells(rows, 0)
    prediction = {}
    choice = ""
    for width, row in obs.items():
        scores = {
            a: [{k: 0.5 * log(v) for k, v in order["ratios"].items()} for order in arm]
            for a, arm in row.items()
        }
        prediction[width] = scores
        choice += min(
            "SJ", key=lambda a: max(v for order in scores[a] for v in order.values())
        )
    return {
        "training": sha(encode(rows)),
        "choice": choice,
        "prediction": prediction,
        "update_from_holdout": False,
        **plan.DENY,
    }
