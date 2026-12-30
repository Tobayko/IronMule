"""Factorial accounting and a strict supplement to the existing reader vetoes."""

from ironmule._experience_store import encode, sha

from . import dream_scale665_flow as extract
from . import dream_stripes658_limit as prior
from .dream_match import need

CONTROL = "2a7e0976029c770534cd4005e78cb441f0b2b121702d7ef7dea57d3336cf3777"
NAMES = ("byte1", "byte2", "half_pair")
SHADOW = prior.STATUS


def observe(rows, report, mask):
    need(
        sha(encode(rows)) == report["physical_words"]
        and type(mask) is int
        and mask in range(8),
        "unregistered stream",
    )
    faults = []
    evidence = {}
    for name in prior.MODES:
        item = report["inherited"][name]
        body = rows[item["start"] : item["end"] + 1]
        need(
            sha(encode(body)) == item["body"] and len(body) == item["sites"],
            "changed loop",
        )
        try:
            proof = extract.trace(body, mask)
        except ValueError as exc:
            faults.append(name + ": " + str(exc))
        else:
            evidence[name] = proof
    return evidence, faults


def summary(panel, stream, control, population, order):
    need(
        type(order) is tuple
        and order == tuple("73561240")
        and panel["0"]["physical_words"] == CONTROL
        and sha(encode(stream["0"])) == CONTROL,
        "wrong production control",
    )
    models, base = prior.score(panel, stream, control, population, order)
    need(
        "0" in base
        and models["0"]["delta"] == dict.fromkeys(prior.MODES, 0)
        and models["0"]["registers"] == 118,
        "missing usable control",
    )
    comparisons = []
    for b, factor in enumerate(NAMES):
        for i in range(8):
            if i & (1 << b):
                continue
            a, z = str(i), str(i | (1 << b))
            for mode in prior.MODES:
                p, q = (panel[k]["inherited"][mode] for k in (a, z))
                comparisons.append(
                    {
                        "factor": factor,
                        "control": a,
                        "arm": z,
                        "mode": mode,
                        "sites": q["sites"] - p["sites"],
                        "registers": panel[z]["registers"] - panel[a]["registers"],
                        "body_changed": q["body"] != p["body"],
                        "accepted_basis": z in base,
                    }
                )
    interactions = {}
    for k in prior.MODES:
        effects = {}
        # Full finite difference at the omitted intervention level.
        for mask in range(8):
            now = panel[str(mask)]["inherited"][k]["sites"]
            effect = now - sum(v for i, v in effects.items() if i & mask == i)
            effects[mask] = effect
        need(
            all(
                sum(v for i, v in effects.items() if i & mask == i)
                == panel[str(mask)]["inherited"][k]["sites"]
                for mask in range(8)
            ),
            "factor error",
        )
        interactions[k] = list(effects.values())
    hits = {
        factor: {
            mode: sum(
                r["factor"] == factor and r["mode"] == mode and r["sites"] == -4
                for r in comparisons
            )
            for mode in prior.MODES
        }
        for factor in NAMES
    }
    need(len(comparisons) == 36 and set(hits) == set(NAMES), "missing interventions")
    results = {}
    for key in prior.KEYS:
        item = models[key]
        body = stream[key]
        evidence, unknown = observe(body, panel[key], int(key))
        veto = list(item["reasons"])
        if key == "0":
            need(
                not unknown
                and not veto
                and all(p["count"] == 28 for p in evidence.values()),
                "unreproducible control",
            )
            veto.append("control")
        if unknown:
            veto.append("scale_wiring")
        if item["shape"] is not None:
            for mode in prior.MODES:
                costs = item["shape"]["costs"][mode]
                if not all(
                    costs[bound] < control[mode][bound]
                    for bound in ("max_path", "min_path")
                ):
                    veto.append("no_strict_saving_" + mode)
        # A first-pass shape decision is not a guard or a launch proof.
        if len(body) < 41 or body[:9] != stream["0"][:9]:
            veto.append("unverified_empty")
        if item["shape"] is not None:
            fork = item["shape"]["fork"]
            other = item["shape"]["other"]
            if (
                fork - other != 11
                or body[fork][0:2] != ("@!P1", "BRA")
                or body[fork][2][0] != "P2"
            ):
                veto.append("unverified_entry")
            expected = ("", "ISETP.GE.U32.AND", ["P1", "PT", "R2", "0x4", "PT"])
            if body[other:fork].count(expected) != 1:
                veto.append("changed_guard")
        allowed = not veto
        need(
            not allowed
            or (
                key in base
                and item["probe_only"]
                and not unknown
                and len(evidence) == 3
                and panel[key]["preflight"]
            ),
            "preflight bypass",
        )
        results[key] = {
            "paths": item,
            "refusals": sorted(set(veto)),
            "wiring": evidence,
            "unresolved": unknown,
            "consider": allowed,
        }
    keep = [k for k in base if results[k]["consider"]]
    return dict(
        results=results,
        pool=keep,
        registered=list(order),
        deltas=comparisons,
        interactions=interactions,
        matched=hits,
        forecast=all(sum(x.values()) >= 9 for x in hits.values()),
        combined="7" in keep,
        next="full_build" if keep else "pause",
        **SHADOW,
    )
