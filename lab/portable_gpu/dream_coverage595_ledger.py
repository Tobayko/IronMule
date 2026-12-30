"""Bind a complete public execution record to its independent forecast.

No worker code is executed here. A replay verifies counters, output
commitments and scopes for all layers, including the empty positions.
"""

import json
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_coverage595_geometry as geometry
from . import dream_coverage595_numerics as direct
from .dream_match import need
from .dream_pairs494_counters import get, same, unpack

series = geometry.series
codes = series.codes
fore = series.fore


def chunk(raw, name):
    body = unpack(raw[name], 1 << 20)
    rows = json.loads(body)
    need(
        type(rows) is list and 0 < len(rows) <= 64 and body == encode(rows),
        "uncommitted job list",
    )
    return rows


def reconcile(raw, templates):
    """Use only the old counter templates, never the replies to this trial."""
    base = get(raw, "base591")
    layout = get(raw, "bound591")
    counts = direct.distribution(raw)
    archive = get(raw, "census588")
    panels = archive["panels"][1]
    writers = get(raw, "success572")["responses"]["tagged"]
    addresses = get(raw, "address595")
    reference, numerics = direct.verify(raw, counts, layout, panels)
    prices = fore.prices(templates, archive["widths"])
    same({str(k): v for k, v in prices.items()}, get(raw, "before593")["prices"])
    same(layout["summary"], series.assignment.summary(layout["records"]))
    same(
        get(raw, "calibrated591")["signatures"],
        {f"{k}_{j}_{s}": sha(h + t) for (k, j, s), (h, t) in templates.items()},
    )
    need(
        base["lesson"] == addresses["baseline"] == direct.PARENT
        and layout["order"] == sha(encode(layout["records"]))
        and len(writers) == len(panels) == len(counts) == 159
        and direct.BINARY == base["binary"]
        and base["views"] == codes.trace.ir.PINS,
        "unexpected source",
    )
    for k, v in layout["anchors"].items():
        need(sha(raw[k]) == v, "source identity mismatch")
    plans = []
    prices_by_layer = []
    geometry_keys = []
    inputs = {}
    for i, rec in enumerate(layout["records"]):
        name = f"plans593-{i:03}.z"
        jobs = chunk(raw, name)
        inputs[name] = sha(raw[name])
        geometry_keys.append(
            geometry.validate(counts[i], writers[i], panels[i]["identity"], rec, jobs)
        )
        bill = fore.accounting(
            rec["widths"], prices, writers[i]["metrics"], panels[i]["totals"]["v583"]
        )
        need(
            # One fused output per row on the device, two preactivations
            # per row in the independent diagnostic stream.
            bill["reader"]["global_output"] == rec["assigned"] * 512 * 4
            and 2 * bill["reader"]["global_output"]
            == 4 * sum(v["words"] for v in jobs),
            "changed output volume",
        )
        plans.append(jobs)
        prices_by_layer.append(bill)
    same(geometry_keys, addresses["order"])
    total = series.inventory(layout["records"], plans)
    need(
        addresses["ctas"] == total["ctas"]
        and addresses["wrap_fields"] == 5 * total["ctas"],
        "incomplete carry evidence",
    )
    start = get(raw, "before594")
    committed = get(raw, "forecast593")
    contract = start["contract"]
    same(
        contract,
        dict(
            pins=contract["pins"],
            base=direct.PARENT,
            assignment=layout["order"],
            reference=numerics["oracle"],
            price=sha(encode(prices_by_layer)),
            views=base["views"],
            binary=base["binary"],
            outputs=[row["direct"] for row in reference],
            hypotheses="complete_tagged_routing_on_captured_activations",
            **direct.SHADOW,
        ),
    )
    before = get(raw, "before592")["sources"]
    need(
        len(before) == 29
        and len(contract["pins"]) == 44
        and all(contract["pins"].get(k) == v for k, v in before.items())
        and all(k in raw and sha(raw[k]) == v for k, v in contract["pins"].items()),
        "changed pre-run inputs",
    )
    same(start, {"start": start["start"], "contract": contract})
    need(
        type(start["start"]) is int
        and type(committed["end"]) is int
        and numerics["end"] < start["start"] < committed["end"],
        "late or overlapping forecast",
    )
    same(
        committed,
        dict(
            start=start["start"],
            end=committed["end"],
            contract=sha(encode(contract)),
            inventory=total,
            inputs=inputs,
            order=sha(encode(plans)),
            **direct.SHADOW,
        ),
    )
    session = dict(
        seed=sha(encode(committed)),
        binary=base["binary"],
        views=base["views"],
        start=committed["end"],
        order=committed["order"],
        **direct.SHADOW,
    )
    return session, plans, prices_by_layer, numerics, reference


def replay_layer(jobs, material, session, workers, clock, chain):
    """One bounded group. Require fresh child identities and exact status."""
    need(
        type(material) is list and len(material) == len(jobs) > 0,
        "incomplete execution",
    )
    elapsed = 0
    for job, record in zip(jobs, material, strict=True):
        need(
            type(record) is list
            and len(record) == 3
            and type(record[2]) is str
            and record[2].isascii(),
            "missing worker status",
        )
        claim, response, monitor = record
        clock = series.verify(
            job, session, claim, response, monitor.encode("ascii"), clock, workers
        )
        chain = sha(encode([chain, claim, response]))
        elapsed += response["step"]["elapsed_ns"]
    return clock, chain, elapsed


def replay(raw, session, plans, costs, reference):
    same(get(raw, "session594"), session)
    coverage = get(raw, "bound591")["records"]
    need(len(plans) == len(costs) == len(coverage) == 159, "incomplete layers")
    workers = set()
    clock = session["start"]
    chain = session["seed"]
    total = Counter()
    amounts = Counter()
    scope = []
    commitments = {}
    for i, (jobs, bill, rec) in enumerate(zip(plans, costs, coverage, strict=True)):
        name = f"rows595-{i:03}.z"
        material = chunk(raw, name)
        commitments[name] = sha(raw[name])
        clock, chain, duration = replay_layer(
            jobs, material, session, workers, clock, chain
        )
        expected = reference[i % 3]["inputs"][i // 3]
        words = sum(v["words"] for v in jobs)
        need(
            words == 8192 * expected["n"] == 1024 * rec["assigned"], "wrong word count"
        )
        part = dict(
            index=i,
            assignments=rec["assigned"],
            words=words,
            response=expected["output"],
            work=rec["work"],
            timing_scope="isolated_cpu_worker",
            price=sha(encode(bill)),
            commands=len(jobs),
            chain=chain,
            elapsed_ns=duration,
            end=clock,
            **direct.SHADOW,
        )
        same(get(raw, f"covered594-{i:03}"), part)
        scope.append(sha(encode(part)))
        total.update(
            {
                "words": words,
                "elapsed_ns": duration,
                "commands": len(jobs),
                "assignments": rec["assigned"],
            }
        )
        for plan in jobs:
            amounts[plan["kind"]] += 1
            amounts["idle_only"] += int(plan["words"] == 0)
            amounts["ctas"] += plan["ctas"]
    complete = get(raw, "complete594")
    need(
        type(complete["end"]) is int
        and clock < complete["end"]
        and total["commands"] == len(workers) == 4104
        and total["words"] == 87220224
        and total["assignments"] == 85176
        and amounts["ctas"] == 410808,
        "incomplete proof",
    )
    same(
        complete,
        dict(
            start=session["start"],
            end=complete["end"],
            result=chain,
            session=sha(encode(session)),
            inputs=sha(encode(plans)),
            layers=159,
            workers=4104,
            **direct.SHADOW,
        ),
    )
    return dict(
        layers=159,
        workers=len(workers),
        receipts=sha(encode(commitments)),
        responses=sha(encode(scope)),
        chain=chain,
        wall_ns=complete["end"] - session["start"],
        worker_ns=total["elapsed_ns"],
        assignments=total["assignments"],
        words=total["words"],
        assignment_mix=dict(amounts),
        timing_scope="isolated_cpu_worker",
        **direct.SHADOW,
    )
