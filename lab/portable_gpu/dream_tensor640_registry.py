"""Independently match a three-path execution plan to the last two-path run.

Inputs are a closed evidence mapping. This module has no worker, activation
path, or experiment-selection capabilities.
"""

import json
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_tensor639_geometry as geometry
from . import dream_tensor639_reference as reference
from . import dream_tensor640_session as series
from .dream_match import need
from .dream_pairs494_counters import get, same, unpack

# isort: split
from .dream_coverage595_ledger import chunk

fore = series.fore
direct = reference.direct
PARENT = "0ecf0a6e8b9a20073394b03b1f8811b438f74caebb0d6497575be004ba7734b0"
DECISION = "283ababef259a97bd6be63c2b174af807eb18cf0f27c15dfb0e12541e329569c"
FORECAST = "527803cbe0e1cc8cba078f74c7719b9032500729f4ab7aaf502018c4b3ae5624"
SCOPE = "three_paths_all_tagged_assignments_and_idle_slots"


def catalogue(raw):
    """Only reconstruct signatures committed before the 120-case validation."""
    payload = unpack(raw["templates636.z"])
    need(sha(payload) == FORECAST, "wrong calibration source")
    items = json.loads(payload)
    table = {
        tuple(row["key"]): (bytes.fromhex(row["head"]), bytes.fromhex(row["tail"]))
        for row in items
    }
    need(
        len(table) == len(items) == 34 and encode(items) == payload,
        "incomplete signature set",
    )
    return table


def basis(raw):
    need(sha(raw["routing639.json"]) == DECISION, "replaced independent address plan")
    routing = get(raw, "routing639")
    need(
        all(k in raw and sha(raw[k]) == v for k, v in routing["pins"].items()),
        "changed route metadata",
    )
    counts, old, proofs, doc = reference.verify(raw)
    layout = get(raw, "bound591")
    writers = get(raw, "success572")["responses"]["tagged"]
    calibration = get(raw, "counters636")
    expected = get(raw, "census637")
    rows = expected["expanded"]["records"]
    policy = routing["policy"]
    prices = fore.prices(catalogue(raw), calibration)
    same([prices[i] for i in range(17)], expected["table"])
    need(
        len(writers)
        == len(rows)
        == len(policy["wraps"])
        == len(policy["order"])
        == fore.N
        and expected["envelope"]["safe_for_all_counts"] is True
        and expected["within_observed"] is True
        and layout["order"] == sha(encode(layout["records"])),
        "unmatched assignment or missed regression",
    )
    same(layout["summary"], series.previous.assignment.summary(layout["records"]))
    bills = []
    for i, rec in enumerate(layout["records"]):
        row = rows[i]
        same(row["identity"], old[i]["identity"])
        same(row["before"], old[i]["totals"]["v583"])
        same(row["widths"], rec["widths"])
        same(row["writer"], writers[i]["metrics"])
        bill = fore.fore.accounting(
            rec["widths"], prices, writers[i]["metrics"], row["after"]
        )
        need(
            bill["reader"]["global_output"] == rec["assigned"] * 512 * 4
            and bill["combined"]["issued"] <= row["before"]["issued"],
            "unjustified cost",
        )
        bills.append(bill)
    same(
        policy,
        dict(
            order=policy["order"],
            wraps=policy["wraps"],
            amount=bills,
            population={"single": 3188, "fold": 663, "pair": 337},
            commands=fore.Q,
            assignment=layout["order"],
            stat=sha(encode(calibration)),
            before=sha(encode(expected)),
            template=FORECAST,
            binary=fore.BINARY,
            views=fore.ir.PINS,
            **direct.SHADOW,
        ),
    )
    return counts, old, proofs, doc, layout, writers, policy


def reconcile(raw):
    """Verify each descriptor order, carry stream and priced counter set."""
    counts, old, proofs, doc, layout, writers, policy = basis(raw)
    routing = get(raw, "routing639")
    plans = []
    inputs = {}
    population = Counter()
    for i, rec in enumerate(layout["records"]):
        name = f"plans639-{i:03}.z"
        jobs = chunk(raw, name)
        inputs[name] = sha(raw[name])
        key = geometry.validate(counts[i], writers[i], old[i]["identity"], rec, jobs)
        need(
            key == policy["wraps"][i]
            and 4 * sum(j["words"] for j in jobs)
            == 2 * policy["amount"][i]["reader"]["global_output"],
            "unbound positions",
        )
        plans.append(jobs)
        population.update(j["kind"] for j in jobs)
    same(dict(population), policy["population"])
    inventory = series.inventory(layout["records"], plans, policy["order"])
    start = get(raw, "before640")
    sealed = get(raw, "forecast639")
    contract = start["contract"]
    same(
        contract,
        dict(
            pins=contract["pins"],
            base=PARENT,
            assignment=layout["order"],
            reference=doc["reference"],
            price=sha(encode(policy["amount"])),
            views=policy["views"],
            binary=policy["binary"],
            outputs=doc["outputs"],
            routing=DECISION,
            hypotheses=SCOPE,
            **direct.SHADOW,
        ),
    )
    covered = contract["pins"]
    need(
        covered.get("routing639.json") == DECISION
        and all(covered.get(k) == v for k, v in routing["pins"].items())
        and all(covered.get(k) == v for k, v in get(raw, "start638")["pins"].items())
        and all(
            k in covered
            for k in (
                *reference.RESTORED,
                "freeze639.py",
                "run640.py",
                "link640.py",
                "lab/portable_gpu/dream_tensor640_registry.py",
            )
        )
        and all(k in raw and sha(raw[k]) == v for k, v in covered.items()),
        "changed pre-run inputs",
    )
    same(start, {"start": start["start"], "contract": contract})
    need(
        type(start["start"]) is int
        and type(sealed["end"]) is int
        and max(doc["end"], routing["end"]) < start["start"] < sealed["end"],
        "late or overlapping forecast",
    )
    same(
        sealed,
        dict(
            start=start["start"],
            end=sealed["end"],
            contract=sha(encode(contract)),
            inventory=inventory,
            inputs=inputs,
            order=sha(encode(plans)),
            **direct.SHADOW,
        ),
    )
    session = dict(
        seed=sha(encode(sealed)),
        binary=policy["binary"],
        views=policy["views"],
        start=sealed["end"],
        order=sealed["order"],
        **direct.SHADOW,
    )
    return session, plans, policy["amount"], doc, proofs
