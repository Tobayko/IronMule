"""Bind the 2x2 experiment on narrow and paired expert dispatch.

The original V284 order provides five randomized slots. These slots carry
new names here and never accept the results of an older experiment. Reuse
the exact same pointer for byte-identical selectors. Two differently named
settings may do the same work, particularly on the shorter panels.
"""

from __future__ import annotations

from . import dream_device284 as stock
from . import dream_device285 as driver
from . import dream_device285_work as source
from . import dream_device286 as original
from . import dream_device737 as dispatch

need = stock.need
ARMS = ("routed", *dispatch.POLICIES)
LABEL = dict(zip(stock.ARMS, ARMS, strict=True))
CELLS = len(stock.LENGTHS) * len(dispatch.POLICIES) * len(stock.ORDERS)
WINDOWS = CELLS * stock.ROUNDS * 3
LAUNCHES = WINDOWS * stock.INNER + len(stock.LENGTHS) * (2 + len(ARMS))


def blocks(panel):
    for iteration, slot, order in stock.blocks(panel):
        yield iteration, LABEL[slot], order


def descriptors(i, ranks, destinations, legacy):
    """Prove the ownership of each row before sharing equivalent inputs."""
    need(
        type(i) is int
        and 0 <= i < len(stock.LENGTHS)
        and type(ranks) is bytes
        and len(ranks) == stock.LENGTHS[i] * 8,
        "wrong panel",
    )
    packets, aliases, evidence = {}, {}, {}
    for policy in dispatch.POLICIES:
        raw = dispatch.prepare(ranks, policy)
        row = dispatch.audit(ranks, destinations, raw, policy)
        if policy == "legacy":
            need(raw == legacy, "different control descriptors")
        owner = aliases.setdefault(raw, policy)
        packets[owner] = raw
        evidence[policy] = dict(row, alias=owner)
    return packets, evidence


def program(inputs, records):
    """Build the full allocation list and immutable plan from verified V284 data."""
    need(
        stock.digest(stock.encode(inputs) + b"\n") == source.SPEC,
        "unrecognized input set",
    )
    need(type(records) is list and len(records) == len(stock.LENGTHS), "missing input")
    staged, panels = [], []
    total = original.bytes_used(inputs)
    for i, (parts, witness, slots) in enumerate(records):
        activations, destinations, legacy = parts
        panel = inputs["panels"][i]
        need(
            panel["panel"] == i
            and panel["n"] == stock.LENGTHS[i]
            and panel["slots"] == slots
            and all(type(x) is bytes for x in (*parts, witness))
            and panel["buffers"] == list(map(stock.digest, parts))
            and panel["challenge"] == stock.digest(witness),
            "unexpected panel data",
        )
        hist = inputs["histograms"][i] if i < 8 else None
        ranks = dispatch.vectors.ranks(i, hist)
        need(panel["ranks"] == stock.digest(ranks), "wrong routes")
        packets, evidence = descriptors(i, ranks, destinations, legacy)
        count = len(packets)
        total += (count - 1) * (len(legacy) + 2 * driver.RED)
        panels.append(
            {
                "i": i,
                "n": panel["n"],
                "set": panel["source"],
                "witness": panel["challenge"],
                "slots": len(slots),
                "policies": evidence,
                "sequence": stock.digest(stock.encode(list(blocks(i)))),
            }
        )
        staged.append((activations, destinations, packets, witness, tuple(slots)))
    need(
        total <= driver.MAX_ALLOC and sum(r["slots"] for r in panels) * 512 == 64512,
        "invalid capacity",
    )
    contract = {
        "schema": "ironmule.expert-dispatch/1",
        "inputs": source.SPEC,
        "weights": {name: row["sha"] for name, row in inputs["weights"].items()},
        "images": {k: v[1] for k, v in dispatch.SYMBOLS.items()}
        | {"oracle": driver.ORACLE},
        "panels": panels,
        "allocated_bytes": total,
        "windows": WINDOWS,
        "launches": LAUNCHES,
        "order": stock.rank(range(len(stock.LENGTHS)), "panels"),
        "timing": False,
        "service": False,
        "g2": False,
    }
    verify(contract)
    return staged, contract


# Frozen from the independently reconstructed stock and treatment inputs.
MANIFEST = "d24b4b78ad4f4e42c787938ce2c010afc4967c1c34e62fd778206fa65e30fcdc"
SYMBOLS = "4d7dfd3beacfdb6afe816c2081dbbb0c8924758c87ef1c01b704436d6c879da5"


def verify(contract):
    need(
        stock.digest(stock.encode(contract) + b"\n") == MANIFEST,
        "dispatch plan changed",
    )


def images(cubins):
    need(
        type(cubins) is dict
        and set(cubins) == {"routed", "columns", "oracle"}
        and type(cubins["oracle"]) is bytes
        and stock.digest(cubins["oracle"]) == driver.ORACLE,
        "incomplete image set",
    )
    meta = {k: dispatch.signature(k, cubins[k]) for k in dispatch.SYMBOLS}
    meta["oracle"] = dict(
        stock.signature(cubins["oracle"], "oracle_glu", [8, 8]), dynamic=0
    )
    need(stock.digest(stock.encode(meta)) == SYMBOLS, "changed device entries")
    return meta


def read_plan(raw):
    need(stock.digest(raw) == MANIFEST, "unrecognized manifest")
    record = original.strict(raw)
    verify(record)
    return record
