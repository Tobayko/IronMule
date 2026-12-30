"""Replay the numerical and address commitments without the private model.

No command execution, performance transfer, training, or serving action.
Prior model data and unredacted input/output columns are never published.
"""

from pathlib import PurePosixPath

from ironmule._experience_store import sha

from . import dream_coverage595_ledger as ledger
from . import dream_coverage596_breakdown as split
from . import dream_coverage596_checks as controls
from . import dream_coverage596_priority as priority
from . import dream_frontier590_counters as previous
from .dream_match import need
from .dream_pairs494_counters import digest, get, same


def name(path):
    parts = PurePosixPath(path).parts
    need(
        "/".join(parts) == path
        and (
            len(parts) == 1
            or parts[:-1]
            in (("lab", "portable_gpu"), ("tests", "engine"), ("ironmule",))
        )
        and all(p not in ("", ".", "..") and not p.startswith(".") for p in parts)
        and parts[-1].endswith((".log", ".py", ".z", ".json", ".md")),
        "invalid job key",
    )
    if len(parts) == 1:
        return path
    need(path.endswith(".py"), "foreign resource")
    return "bound595-" + parts[-1]


def material(raw):
    witness = get(raw, "witness595")
    available = witness["data"]
    need(
        type(available) is dict and all(digest(v) for v in available.values()),
        "missing evidence",
    )
    keys = {path: name(path) for path in available}
    need(len(set(keys.values())) == len(keys), "aliased input")
    members = {path: raw[k] for path, k in keys.items()}
    same({path: sha(v) for path, v in members.items()}, available)
    table = get(raw, "linked595")
    added = {"session594.json", "complete594.json", "linked595.json"}
    for i in range(159):
        added.update((f"covered594-{i:03}.json", f"rows595-{i:03}.z"))
    need(added.isdisjoint(table["anchors"]), "post hoc anchor")
    same(available, table["anchors"] | {k: sha(members[k]) for k in added})
    return members


def check(raw):
    controls.pinned(raw)
    witness = get(raw, "witness595")
    linked = get(raw, "linked595")
    archive = material(raw)
    templates = ledger.codes.identify(archive, previous.pages590(archive))
    session, plans, bills, numerics, answers = ledger.reconcile(archive, templates)
    proof = ledger.replay(archive, session, plans, bills, answers)
    orders = {
        f"rows595-{i:03}.z": sha(archive[f"rows595-{i:03}.z"]) for i in range(159)
    }
    same(
        witness,
        dict(
            reference=numerics,
            observed=proof,
            data=witness["data"],
            orders=orders,
            **ledger.direct.SHADOW,
        ),
    )
    same(
        linked,
        dict(
            reference=numerics,
            session=session,
            anchors=linked["anchors"],
            inventory=get(archive, "forecast593")["inventory"],
            negatives={
                "shape:" + k: 159
                for k in ("answers", "carries", "stdout", "vectors", "order")
            },
            review=sha(raw["review595.py"]),
            code={
                k: sha(raw["dream_coverage595_" + k + ".py"])
                for k in ("numerics", "geometry", "ledger")
            },
            checked=linked["checked"],
            **ledger.direct.SHADOW,
        ),
    )
    first = ledger.chunk(archive, "rows595-000.z")[0][0]
    need(
        type(linked["checked"]) is int
        and session["start"] < linked["checked"] < first["start"]
        and proof["words"] == numerics["words"]
        and proof["assignments"] == numerics["assignments"],
        "forecast is not prospective",
    )
    first = get(raw, "operands593")
    need(
        type(first["observed"]) is int
        and numerics["end"] < first["observed"] < get(raw, "before594")["start"]
        and type(first["stamps"]) is list
        and len(set(first["stamps"])) == len(first["stamps"]) == 3
        and all(digest(v) for v in first["stamps"]),
        "unbound operand registration",
    )
    same(
        first,
        dict(
            stamps=first["stamps"],
            observed=first["observed"],
            proof=numerics,
            **ledger.direct.SHADOW,
        ),
    )
    return proof, numerics, bills


def pack(raw):
    proof, direct, bills = check(raw)
    prior = get(raw, "lesson590")
    need(
        prior["required"] == "verify_all_live_columns_on_expanded_routes"
        and prior["trial"] == sha(raw["report590.json"])
        and prior["next"] == "pause"
        and not prior["measurement_qualified"]
        and prior["advisory_only"] is True,
        "unexpected parent decision",
    )
    inventory = get(raw, "forecast593")["inventory"]
    selection = priority.priorities(raw)
    same(selection, get(raw, "priority596"))
    evidence = get(raw, "address595")
    accuracy = get(raw, "before593")
    calibration = get(raw, "calibrated591")
    retry = get(raw, "interlock593")
    same(retry["verified"], {"jobs": 68, "words": 557056, "receipts": 9})
    same(accuracy["prior"], {"ctas": 1200, "words": 835584, "jobs": 14, "actual": 68})
    need(
        sum(accuracy["rejected"].values()) == 600
        and sum(calibration["negatives"].values()) == 1242
        and calibration["fields"] == 6000
        and len(calibration["signatures"]) == 34
        and retry["reconstructed"] is True
        and sum(evidence["rejected"].values()) == 795,
        "incomplete preflight",
    )
    amounts = {
        arm: {
            field: sum(row[arm][field] for row in bills) for field in ledger.fore.FIELDS
        }
        for arm in ("combined", "reader", "writer")
    }
    same(
        amounts["combined"], get(raw, "census588")["expanded"]["all"]["totals"]["v583"]
    )
    need(
        amounts["reader"]["global_output"] * 2 == 4 * proof["words"],
        "changed diagnostic volume",
    )
    return {
        "predecessor": ledger.direct.PARENT,
        "inventory": inventory,
        "host": proof,
        "panels": split.coverage(raw, direct, proof, bills),
        "reference": direct,
        "prices": amounts,
        "stream": controls.independent(raw, inventory),
        "memory_rehearsal": controls.rehearsal(raw),
        "checks": {
            "geometry": evidence["rejected"],
            "warmup": accuracy["rejected"],
            "signature": calibration["negatives"],
            "carry_fields": evidence["wrap_fields"],
            "rehearsal": accuracy["prior"],
            "shape": get(raw, "linked595")["negatives"],
        },
        "focus": {
            "widths": selection["target"],
            "selector": selection["selector"],
            "agreement": selection["top_two_agree"],
            "criterion": selection["algorithm"],
            "opportunity": sha(raw["priority596.json"]),
        },
        "numerical": "all_observed_gate_up_preactivations_exact",
        "accuracy": None,
        "latency": None,
        "device_execution": False,
        "qualified": False,
        "service": False,
        "production_updates": 0,
        "learning_advantage": False,
        "hardware_transfer": False,
        "usd": 0,
        "grant": False,
        "adopt": False,
        "g2": False,
        "next_experiment": "synthesize_unpadded_narrow_integer_reader",
    }
