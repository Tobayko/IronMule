"""One integration on fresh CPU workloads. Bind the prediction before timing."""

from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_head107_memory as prior
from . import dream_head108_worker as worker
from .dream_match import need

PARENT = "bdcc1e649240ed559ae1e51a54eded4ee25db48cfd09f04ea363f25c4b22fafd"


def predict(data):
    lesson = prior.diagnose(data)
    need(
        sha(encode(lesson)) == PARENT
        and lesson["next"] == "test_selected_widths_in_fresh_wave"
        and lesson["tested_only"] == list(worker.WIDTHS) == list(range(2, 8)),
        "not all narrow widths confirmed",
    )
    fractions = {
        r["width"]: median(d["savings"] for d in r["orders"])
        for r in data["comparison"]["rows"]
        if r["width"] in worker.WIDTHS
    }
    need(min(fractions.values()) > 0, "invalid forecast")
    waves = []
    for p in data["plan"]["profiles"]:
        value = sum(cost * fractions.get(n, 0) for n, cost in p["width_ns"])
        waves.append(value / p["wave_ns"])
    return {
        "prior": PARENT,
        "assumption": "isolated fractional savings at fixed other costs",
        "eligible": list(worker.WIDTHS),
        "wave_prediction_mixed": waves,
        "wave_prediction_simultaneous": None,
        "pair_prediction": fractions[2]
        * median(p["pair_share"] for p in data["plan"]["profiles"]),
        "service_effect": None,
        "max_trials": 1,
        **prior.p.plan.DENY,
    }
