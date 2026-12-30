"""Replay all three compiler cohorts. Keep the censored attempt in the ledger."""

from fractions import Fraction

from ironmule._experience_store import encode, sha

from . import dream_bind674_comparison as follow
from . import dream_transcript671_benchmark as benchmark
from . import dream_uniform669_flow as invariant
from .dream_match import need
from .dream_pairs494_counters import get, same

judge = follow.judge


def diagnostics(raw):
    a = get(raw, "resolved672")
    b = get(raw, "resolved673")
    proof = get(raw, "failure672")
    benchmark.no_rights(a, b, proof)
    for k, data, identity in (
        ("672", a, "0e9b416475eb70b8d67c68f3fec93893040b1e4c1f937e9e8fafb94080d9a092"),
        ("673", b, "090e3fecafa494ca627541da10a23b8171e5d8c2b20b2ea344e3a292d853dba4"),
    ):
        report = data["claim"]
        family = report["family"]
        intent = get(raw, "intent" + k)
        previous = get(raw, "intent" + family)
        same(intent["forecast"], previous["forecast"])
        same(intent["proof"], previous["proof"])
        observed = get(raw, "begin" + k)["units"]["s"]
        need(
            report["unit"] == k
            and sha(encode(report)) == identity
            and data["target"] == sha(encode(intent))
            and data["failure"] == sha(encode(proof))
            and intent["pre"] == previous["pre"]
            and intent["source"] == report["revised"] == observed["source"]
            and previous["source"] == report["source"]
            and report["edits"] == 40
            and len(report["matched"]) == 14
            and len(report["production"]) == 8
            and all(
                observed["entries"][j]["header"] == v
                for j, v in report["production"].items()
            )
            and report["detected_before_compiler"] is (k == "673"),
            "unregistered symbol recovery",
        )
    need(
        follow.resolver.expected(a["claim"]["matched"]) == raw["stage665sa3.stderr"]
        and sum(a["rejected"].values()) == 130
        and sum(b["rejected"].values()) == 88
        and proof["failure"]["note"]["matches"] == 14
        and proof["failure"]["build_attempt"] is True,
        "unexpected diagnosis",
    )
    return {"abort": proof["failure"], "repairs": [a, b]}


def footprint(raw, cut):
    origin = get(raw, "origins669")
    base = get(raw, "origins665")
    record = get(raw, "review673")
    registered = get(raw, "prereq673")
    need(
        sha(encode(origin))
        == "9b7eaefc07799b69635ab57df88bacada2a786d292d0b5b2540614f711f09fd4"
        and origin["stream"] == invariant.CONTROL
        and record["prior"] == sha(encode(origin))
        and registered["targets"]["673"] == sha(raw["intent673.json"])
        and cut < registered["t"],
        "foreign cohort",
    )
    benchmark.no_rights(record, origin, registered)
    benchmark.pins(raw, record["pins"])
    rows, decoded, values, costs, stop = judge.read_unit(
        raw, "673", registered["t"], set()
    )
    order = tuple(get(raw, "intent673")["forecast"]["order"])
    result = invariant.assess(
        base["charges"], decoded, rows["study"], origin, base["population"], order
    )
    same(result, record["inspection"])
    need(
        not result["pool"]
        and result["forecast"]["triple"] == 4608
        and result["forecast"]["shorter"] == 7
        and sum(record["rejected"].values()) == 372
        and sum(costs) == rows["inspect_ns"]
        and rows["aliases"] == 0
        and rows["eligible"] is False,
        "unexpected footprint census",
    )
    return {
        "ended": stop,
        "paths": values,
        "forecasts": result["forecast"],
        "refusals": {k: r["refusals"] for k, r in result["results"].items()},
        "build": rows["compiled_ns"],
        "inspect": sum(costs),
    }


def replay(raw):
    recovered = get(raw, "decision674")
    pre = get(raw, "commit667")
    repair = get(raw, "prereq672")
    evidence = get(raw, "mutate674")
    benchmark.no_rights(recovered, pre, repair, evidence)
    for row in (recovered["links"], recovered["data"], evidence["budget"], pre["pins"]):
        benchmark.pins(raw, row)
    need(
        recovered["commit"] == sha(raw["commit667.json"])
        and repair["initial"]
        == sha(encode(pre))
        == "aebcf0aad865395cb1e64f1c057bb7ef9c6bd2cf8645f8776e2daa2e8848d31c"
        and pre["model"] == repair["source"] == sha(encode(pre["state"]))
        and get(raw, "overhead674")["body"]
        == evidence["body"]
        == sha(encode(recovered))
        and evidence["scripts"] == sha(raw["challenge674c.py"])
        and sum(evidence["counterexamples"].values()) == 546
        and recovered["checked"] == 3396,
        "missing counterproof",
    )
    screened = follow.replay(raw, pre["state"], pre["t"], repair["t"])
    same(screened, recovered["review"])
    need(
        screened["comparison"]["forecast"]
        and not screened["comparison"]["decision"]
        and screened["decision"] == "pause"
        and screened["training_advantage"] is None
        and screened["total_cost_with_failure"] is None
        and not screened["original_complete"]
        and screened["inspections"] == 16,
        "wrong policy conclusion",
    )
    stats = {}
    for k, v in screened["results"].items():
        need(not v["pool"], "unexpected static candidate")
        losses = v["forecast"]["losses"]
        reduction = {}
        for metric in ("mae", "mse"):
            current = Fraction(*losses["6"][metric])
            runner = min(
                Fraction(*row[metric]) for j, row in losses.items() if j != "6"
            )
            need(0 < current < runner, "different fit")
            gain = 1 - current / runner
            reduction[metric] = [gain.numerator, gain.denominator]
        stats[k] = {
            "arm": follow.NAMES[k],
            "routes": v["values"],
            "improvement": reduction,
            "losses": {j: [row["mae"], row["mse"]] for j, row in losses.items()},
            "timing": [v["build"], v["inspect"]],
        }
    for race in screened["comparison"]["totals"].values():
        need(
            all(
                Fraction(*x["hits"]) == 0 and x["cost_per_hit"] is None
                for x in race.values()
            ),
            "unearned credit",
        )
    return dict(
        hypotheses=stats,
        fit=get(raw, "overhead674")["fit_cpu_ns"],
        confirmed=False,
        matched=get(raw, "review672")["inspection"]["matched"],
        lower=get(raw, "review658")["estimates"]["shorter"],
        trials=screened["comparison"],
        overhead=diagnostics(raw),
        uniform=footprint(raw, screened["completed"]),
        device_cost=None,
        qualifications=0,
        **benchmark.RIGHTS,
    )
