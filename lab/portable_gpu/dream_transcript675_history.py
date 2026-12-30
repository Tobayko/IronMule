"""Replay the numerical and policy evidence that preceded the new probes."""

import json

from ironmule import expert_profile, expert_residency
from ironmule._experience_store import encode, sha

from . import dream_compact644_portable as transport
from . import dream_compact645_ablation as cause
from . import dream_sparse604_replay as sparse
from . import dream_transcript671_benchmark as benchmark
from .dream_match import need
from .dream_pairs494_counters import get, same, unpack


def direct(raw):
    record = get(raw, "observe604")
    faults = get(raw, "mutate604")
    decision = get(raw, "decision609")
    benchmark.pins(raw, record["inputs"])
    answer = sparse.audit({k: raw[k] for k in record["inputs"]})
    same(answer, record["report"])
    benchmark.no_rights(answer, record, faults)
    checks = {k: sum(faults[k].values()) for k in ("jobs", "receipts", "restarts")}
    same(checks, {"jobs": 3315, "receipts": 11934, "restarts": 2298})
    need(
        faults["valid_prefixes"] == 160
        and faults["method"] == sha(raw["challenge604b.py"])
        and faults["evidence"] == sha(raw["observe604.json"])
        and answer["scope"]["unique_words"] == 9814016
        and answer["scope"]["groups"] == 7040
        and answer["scope"]["workers"] == 663,
        "different direct operands",
    )
    minimum = [
        v["limits"]["2"]["minimum"] for _, v in sorted(decision["programs"].items())
    ]
    same(minimum, [235520, 235520, 228864, 228864, 188416, 188416, 190976, 190976])
    summary = decision["summary"]
    need(
        sha(encode(decision))
        == "6a85470b05be0882a14e1b558eaf29a161856c4fd40c678578c969d200d59806"
        and min(minimum) > 187136
        and decision["next"] == "change_algorithm"
        and summary["reviewed"] == 24
        and summary["unique"] == 18
        and summary["unconditional_adoptions"] == 0
        and all(v["issued_observed"] is None for v in decision["programs"].values()),
        "invalid direct bound",
    )
    return dict(
        observed=answer,
        faults=checks,
        optimistic_two_columns=minimum,
        comparison=187136,
        intervention=summary["intervention"],
        next=decision["next"],
        diagnostic_only=True,
        **benchmark.RIGHTS,
    )


def replay_learning(raw):
    study = get(raw, "review643")
    before = get(raw, "before643")
    benchmark.no_rights(study, before)
    benchmark.pins(raw, before["pins"])
    units = transport.data.panels(raw)
    runs = transport.replay.evaluate(units)
    summary = transport.replay.summarize(runs)
    same(summary, study["summary"])
    need(
        study["proof"] == sha(encode(before))
        and study["trace"] == sha(encode(runs))
        and encode(runs) == unpack(raw["history643.z"])
        and not summary["qualified"]
        and not summary["may_rank"]
        and not summary["calibrated"],
        "invalid policy history",
    )
    doc = transport.emit(units)
    same(doc, get(raw, "study644"))
    plain, clock = transport.verify(doc, runs)
    same(plain, get(raw, "standard644"))
    same(clock, get(raw, "paced644"))
    rates = {
        k: [v["slots"]["4"]["hit"], v["timed"]["hit"]]
        for k, v in summary["policy"].items()
    }
    need(
        summary["positive_units"] == 2
        and rates["dream"] == [1, 1]
        and rates["ranking"] == [2, 2]
        and rates["uniform"][0] == 1.5,
        "different timing replay",
    )
    return dict(
        actual=summary,
        prices=rates,
        registered=study["trace"],
        diagnostic_only=True,
        **benchmark.RIGHTS,
    )


def ablations(raw, *, refit):
    proof = get(raw, "before645")
    records = get(raw, "effects645")
    benchmark.no_rights(proof, records)
    benchmark.pins(raw, proof["pins"])
    same(proof["material"], cause.MATERIAL)
    need(
        records["proof"] == sha(encode(proof)) and type(refit) is bool,
        "unknown ablation",
    )
    result = {}
    for name in cause.FILES:
        packet = raw["choices645-" + name + ".z"]
        entry = records["receipts"][name]
        plan = cause.frozen(raw, name)
        log = json.loads(unpack(packet))
        need(
            sha(packet) == entry["compressed"]
            and entry["state"] == log["state"]
            and len(plan) > 0,
            "changed ablation set",
        )
        if refit:
            same(log, cause.evaluate(raw, name))
        summary = cause.summarize(log)
        same(summary, entry["result"])
        need(
            summary["counterfactual_only"] is True
            and summary["added_samples"] == 0
            and not summary["adopt"],
            "unsafe counterfactual",
        )
        result[name] = {
            "rows": summary["rows"],
            "trace": summary["trace"],
            "effects": {
                k: {
                    "hits": x["hits"],
                    "net": {j: q["net"] for j, q in x["full_policy_effect"].items()},
                }
                for k, x in summary["effects"].items()
            },
        }
    return result


def cli(raw):
    first = get(raw, "portable644")
    current = get(raw, "portable660")
    benchmark.no_rights(first, current)
    benchmark.pins(raw, current["pins"])
    compressed = raw["study644.json"]
    profile = raw["expert659.json"]
    need(
        sha(compressed) == first["study"]
        and sha(profile) == current["study"]
        and first["tool"] == current["older"] == sha(raw["cli644.original"]),
        "different CLI",
    )
    fixed = expert_residency.report(profile, sha(profile), 64)
    same(fixed, get(raw, "decision659"))
    expected = {
        "standard": get(raw, "standard644"),
        "paced": get(raw, "paced644"),
        "fixed": fixed,
        "profile": expert_profile.report(profile, sha(profile)),
    }
    observed = {}
    for key, v in expected.items():
        data = compressed if key in ("standard", "paced") else profile
        actual = v | {"stored": False, "input_sha256": sha(data)}
        signature = sha(encode(actual) + b"\n")
        receipt = current["paths"][key]
        need(
            receipt["signature"] == signature
            and receipt["stored"] is False
            and type(receipt["writes"]) is int
            and receipt["writes"] == 0
            and receipt["profile"] == sha(data)
            and receipt["measured_ns"] > 0,
            "invalid local audit",
        )
        if key in first["paths"]:
            same(actual, get(raw, "cmd644-" + key))
            need(first["paths"][key]["signature"] == signature, "changed older report")
        observed[key] = signature
    return dict(
        study=sha(compressed),
        profile=sha(profile),
        fixed=fixed,
        cli=observed,
        **benchmark.RIGHTS,
    )
