"""Audit the fixed comparison and separate static effects from observed speed."""

import json
from pathlib import Path

from ironmule._experience_store import sha

from . import dream_scale_phase_audit as audit
from .dream_match import need

PIN = "49600011bc8dce36308ece2908bb699c2cbb3bf3c3e4ef86ced2839e62908034"
DATA = Path(__file__).parent / "results/q4k-phase-sm86-20261230.json"


def extra(stream, model, observed, control, rows):
    """Keep the original reader's strict phase-independent conditions."""
    veto = list(model["reasons"])
    if observed["faults"]:
        veto.append("scale_wiring")
    if len(stream) < 41 or stream[:9] != rows[:9]:
        veto.append("unverified_empty")
    shape = model["shape"]
    if shape is None:
        veto.append("unknown_path")
    else:
        fork, other = shape["fork"], shape["other"]
        if (
            fork - other != 11
            or stream[fork][:2] != ("@!P1", "BRA")
            or stream[fork][2][0] != "P2"
        ):
            veto.append("unverified_entry")
        expected = ("", "ISETP.GE.U32.AND", ["P1", "PT", "R2", "0x4", "PT"])
        if stream[other:fork].count(expected) != 1:
            veto.append("changed_guard")
        for mode, bounds in control.items():
            costs = shape["costs"][mode]
            if any(costs[k] >= bounds[k] for k in ("min_path", "max_path")):
                veto.append("no_strict_saving_" + mode)
    return sorted(set(veto))


def _contrasts(arms):
    def contrast(weights):
        return [
            sum(c * arms[k]["sites"][i] for k, c in weights.items()) for i in range(3)
        ]

    return {
        "late": contrast({"2": 1, "4": -1}),
        "early": contrast({"3": 1, "4": -1}),
        "early_with_late": contrast({"1": 1, "2": -1}),
        "late_with_early": contrast({"1": 1, "3": -1}),
        "phase_interaction": contrast({"1": 1, "2": -1, "3": -1, "4": 1}),
        "non_pair": contrast({"4": 1, "0": -1}),
        "isolated_pair": contrast({"5": 1, "0": -1}),
        "other_interaction": contrast({"2": 1, "4": -1, "5": -1, "0": 1}),
        "toggles": contrast({"2": 1, "6": -1, "7": -1, "4": 1}),
        "late_packed": contrast({"6": 1, "4": -1}),
        "late_byte": contrast({"7": 1, "4": -1}),
    }


def review(raw):
    from . import dream_period703_panel as basis
    from . import dream_scale_feedback as feedback
    from . import dream_scale_phases as program

    need(type(raw) is bytes and sha(raw) == PIN, "different phase evidence")
    record = json.loads(raw)
    need(
        record["previous"] == feedback.PIN
        and tuple(record["panels"]) == feedback.KEYS
        and not any(record[k] for k in program.DENY),
        "unexpected phase census",
    )
    prior = json.loads(feedback.DATA.read_bytes())
    for name in ("control", "population", "paths", "toolchain"):
        need(record[name] == prior[name], "unmatched compiler panel")
    streams, reports = {}, {}
    for key, entry in record["panels"].items():
        streams[key], reports[key] = feedback.disassembly(entry, record["control"])
    need(
        streams["0"] == [tuple(q) for q in prior["panels"]["0"]["words"]]
        and reports["0"]["code"] == basis.ORIGINAL,
        "changed control",
    )
    control = record["paths"]
    models, _ = basis.flow.score(
        reports, streams, control, record["population"], feedback.KEYS
    )
    arms = {}
    seen = {v["code"] for v in prior["panels"].values()}
    for variant in program.arms():
        k = variant.key
        entry = record["panels"][k]
        view = reports[k]
        model = models[k]
        observed = audit.compare(streams[k], view, variant.masks)
        need(
            entry["masks"] == list(variant.masks)
            and entry["wiring"] == observed
            and entry["issues"] == model["reasons"]
            and entry["delta"] == model["delta"],
            "unverified observation",
        )
        veto = extra(streams[k], model, observed, control, streams["0"])
        if k not in program.ORDER:
            veto.append("control")
        if entry["code"] in seen:
            veto.append("duplicate")
        seen.add(entry["code"])
        modes = [view["inherited"][name] for name in feedback.MODES]
        arms[k] = {
            "sites": [r["sites"] for r in modes],
            "lead": [r["timing"] and r["timing"]["lead"] for r in modes],
            "bytes": model["bytes"],
            "registers": model["registers"],
            "delta": model["delta"],
            "refusals": veto,
        }
    first = arms["2"]
    return {
        "arms": arms,
        "contrasts": _contrasts(arms),
        "fewer_registers": all(
            first["registers"] < arms[k]["registers"] for k in ("1", "3")
        ),
        "next_for_full_proof": [k for k in program.ORDER if not arms[k]["refusals"]],
        **program.DENY,
    }


if __name__ == "__main__":
    print(json.dumps(review(DATA.read_bytes()), indent=2))
