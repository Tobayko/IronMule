"""Freeze independent load predictions before any new table measurement."""

from dataclasses import asdict

from ironmule._experience_store import encode, sha
from ironmule.expert_seam_cost import price

from . import dream_lanes510_verify as machine
from . import dream_packets568_projection as history
from . import dream_packets569_frontier as prior
from .dream_match import need
from .dream_pairs494_counters import same

OLDER = "4657bf0592abc1ed25d7d93a722073a311f004ff4772207967e1d236f7314b51"
CURRENT = "533336f3628a518e98dafbfcd2b57c26c0951cf64d1a0b0d801d497a91dcaf21"
FIELDS = history.both.FIELDS


def catalogue(rows):
    labels = {}
    for i, r in enumerate(rows):
        need(type(r["width"]) is int and r["width"] == i, "wrong logical group")
        mode = "pair" if i > 8 else "single"
        labels[mode, i] = r["trial"]
        labels["parent", i] = r["parent"]
    need(len(labels) == 34, "missing width")
    return labels


def model(current, earlier):
    need(
        sha(encode(current) + b"\n") == CURRENT
        and sha(encode(earlier) + b"\n") == OLDER,
        "unrecognized compiled evidence",
    )
    rule = prior.learn(current["widths"], current["against552"])
    return rule, catalogue(current["widths"]), catalogue(earlier["widths"])


def predict(hits, record, frozen):
    rule, now, before = frozen
    forecast = price(hits, rule)
    detail = forecast.layout
    first = history.profile.map_cost(hits, now)
    ref = history.profile.map_cost(hits, before)
    need(
        ref["parent"] == first["parent"]
        and first["map"] == ref["map"] == record["map"]
        and first["groups"] == ref["groups"] == detail.paired
        and detail.columns == record["n"]
        and first["widths"]
        == ref["widths"]
        == {str(i): v for i, v in enumerate(detail.widths) if v},
        "changed grouping",
    )
    producer = {}
    for key in ("plain", "tagged"):
        expected, sites = machine.issue_model(hits, key == "tagged")
        producer[key] = sum(sites.values())
        need(
            len(expected) == 256
            and producer[key] == sum(a + b for a, b, _ in expected),
            "incomplete prediction",
        )
    need(producer["tagged"] - producer["plain"] == detail.writer, "wrong writer cost")
    axes = {
        "v531": first["parent"],
        "v552": ref["candidate"],
        "v570": first["candidate"],
    }
    compact = {}
    for label, metric in axes.items():
        need(
            set(metric) == history.profile.FIELDS
            and all(type(v) is int and v >= 0 for v in metric.values())
            and metric["outputs"] == 4096 * record["n"]
            and metric["global_output"] == 16384 * record["n"]
            and metric["issued"] == metric["front"] + metric["loop"] + metric["tail"],
            "wrong tensor scale",
        )
        compact[label] = {k: metric[k] for k in FIELDS}
    need(
        prior.Work.from_counts(axes["v570"], axes["v531"]) == forecast.boundary.reader
        and prior.Work.from_counts(axes["v570"], axes["v552"])
        == prior.Work(-2048 * detail.single, -2048 * detail.single, 0),
        "changed reader cost",
    )
    return {
        "identity": record,
        "reader": compact,
        "writer": producer,
        "issued_vs531": forecast.issued,
        "issued_vs552": -2048 * detail.single,
        "votes": asdict(forecast.boundary),
        "writer_delta": detail.writer,
        "strict_margin": forecast.strict_margin,
        "sites_required": forecast.extra_pair_sites,
    }


def reconcile(pred, plain, tagged):
    rec = pred["identity"]
    n = rec["n"]
    need(
        plain["n"] == tagged["n"] == n
        and rec["ids"] == plain["ids"] == tagged["ids"]
        and rec["map"] == plain["map"] == tagged["map"]
        and all(
            plain[k] == tagged[k] for k in ("empty", "permutation", "before_leader")
        )
        and plain["counts"][6:] == tagged["counts"][6:]
        and plain["table"] != tagged["table"]
        and plain["grouped"] == 0
        and tagged["grouped"] == pred["votes"]["pairs"]
        and not plain["hardware"]
        and not tagged["hardware"],
        "incompatible physical writer",
    )
    exact = {
        "global_input": 8192 * n,
        "global_output": 80 * n + 4096,
        "shared_read": 32 * n,
        "shared_write": 32 * n,
    }
    for k, response in (("plain", plain), ("tagged", tagged)):
        data = response["metrics"]
        need(
            set(data) == set(FIELDS)
            and all(type(v) is int and v >= 0 for v in data.values())
            and all(data[k] == v for k, v in exact.items())
            and all(
                data[f] == response["before_leader"][f] + response["leader"][f]
                for f in FIELDS[:3]
            ),
            "incomplete writer",
        )
        same(pred["writer"][k], data["issued"])
    measured = prior.Work.from_counts(tagged["metrics"], plain["metrics"])
    need(measured.issued == pred["writer_delta"], "residual issue mismatch")
    costs = {}
    for k, data in pred["reader"].items():
        wr = plain if k == "v531" else tagged
        costs[k] = {f: data[f] + wr["metrics"][f] for f in FIELDS}
    need(set(costs) == {"v531", "v552", "v570"}, "invalid experiments")
    for k in ("531", "552"):
        actual = costs["v570"]["issued"] - costs["v" + k]["issued"]
        same(actual, pred["issued_vs" + k])
    return {
        "identity": rec,
        "totals": costs,
        "groups": tagged["grouped"],
        "signed_writer": asdict(measured),
        "next_site": pred["sites_required"],
        "prediction": sha(encode(pred)),
        "device": False,
    }
