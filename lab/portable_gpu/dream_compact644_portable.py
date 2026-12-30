"""Match the installable Dream time comparison to the full compiler receipts."""

from math import isclose

from ironmule import trial_audit, trial_horizon
from ironmule._experience_store import encode, sha

from . import dream_compact643_race as replay
from .dream_match import need

data = replay.data
MILLISECONDS = 3000


def emit(panels):
    groups = []
    prior = data.PINS
    for p in panels:
        items = [[p.name, p.fixed_ns, p.measurements()]]
        step = sha(encode([prior, items]))
        groups.append({"id": step, "parent": prior, "panels": items})
        prior = step
    return {
        "schema": trial_audit.SCHEMA,
        "source": data.PINS,
        "target": sha(encode(["sm_86", data.TOOLCHAIN])),
        "domain": data.DOMAIN,
        "charge": "inspect",
        "setup_ns": data.FIXED,
        "slot_ns": data.CAP,
        "features": 1 + len(data.FEATURES),
        "criteria": len(data.MARGINS),
        "scale": 1,
        "groups": groups,
    }


def verify(doc, log):
    raw = encode(doc) + b"\n"
    slots = trial_audit.report(raw, sha(raw))
    result = trial_horizon.report(raw, sha(raw), MILLISECONDS)
    study = replay.summarize(log)
    need(
        replay.WINDOW.allowance_ns == MILLISECONDS * 1_000_000
        and all(
            r["panels"] == 7
            and r["evaluated"] == 52
            and r["panels_with_hits"] == study["positive_units"]
            and r["next"] == "pause"
            and not any(
                r[k]
                for k in (
                    "adopt",
                    "launch_authorized",
                    "service_qualification",
                    "device_execution",
                    "g2",
                )
            )
            for r in (slots, result)
        ),
        "different eligibility",
    )
    for k in trial_audit.METHODS:
        fixed = slots["comparison"][k]
        summary = study["policy"][k]
        p = summary["slots"]["4"]
        actual = result["comparison"][k]
        timed = summary["timed"]
        for x, y in (
            (fixed["four_slot_hits"], p["hit"]),
            (fixed["ns_including_misses"], p["until_ns"]),
            (actual["expected_hits"], timed["hit"]),
            (actual["elapsed_ns"], timed["elapsed_ns"]),
            (actual["attempts"], timed["trials"]),
            (actual["missed_panels"], timed["regret"]),
            (actual["ns_per_hit"], timed["per_hit_ns"]),
            (actual["mean_first_ns"], timed["first_ns"]),
            (actual["mean_first_attempts"], timed["first_trials"]),
        ):
            need(
                (x is None and y is None)
                or (
                    x is not None
                    and y is not None
                    and isclose(x, y, rel_tol=1e-14, abs_tol=1e-12)
                ),
                "different time comparison",
            )
        for a, b in zip(result["episodes"], log["studies"][1:], strict=True):
            entry = a["results"][k]
            target = b["review"]["timed"][k]
            need(
                a["panel"] == b["name"]
                and entry["hits"] == target["hit"]
                and entry["attempts"] == target["used"]
                and entry["elapsed_ns"] == target["elapsed_ns"],
                "different purchase sequence",
            )
    return slots, result
