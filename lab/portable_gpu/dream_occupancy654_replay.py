"""Verify the differential CPU experiment without a compiler or model access.

The caller supplies separately trusted, sealed file digests. A worker cannot
supply its own root. No timings in this file are GPU or service measurements.
"""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_occupancy647_coverage as coverage
from . import dream_occupancy647_views as views
from . import dream_occupancy648_prefix as terminal
from . import dream_occupancy651_equivalence as transfer
from . import dream_occupancy652_verifier as inspector
from . import dream_occupancy653_journal as session
from . import dream_tensor641_receipts as prior
from .dream_match import need
from .dream_pairs494_counters import digest, get, same, unpack

batch = session.batch
route = transfer.route
CLIP = "2d68b37ffe77ea03357a9927568084e0e3ca3c1becdfffacdad532fd446298c2"
GAPS = "705b581601ee79f120c713534fa31fd06dadd60a132779d804a5dd4345461953"
LIMITS = (
    "gate653",
    "complete653",
    "witness641",
    "final646",
    "decision647",
    "veto648",
    "counters650",
)


def trusted(raw, roots):
    need(type(roots) is dict and set(roots) == set(LIMITS), "missing independent roots")
    for k, value in roots.items():
        need(digest(value) and sha(raw[k + ".json"]) == value, "changed evidence")


def transition(raw):
    """Check all program bytes of the reader, both paths and every page."""
    old = get(raw, "final632")["receipt"]
    new = get(raw, "final646")["receipt"]
    parent, body = (unpack(raw[n]) for n in ("prior632.z", "actual646.z"))
    ancestor = route.ir.image.listing(
        get(raw, "member6156"), unpack(raw["listing6156.z"])
    )
    before, actual = route.decode(
        unpack(raw["listing646.z"]),
        unpack(raw["listing6317.z"]),
        new,
        old,
        body,
        parent,
    )
    check = get(raw, "decision647")
    execution = coverage.observe(before, actual, ancestor)
    need(execution["rejected_single_token"] == 512, "unverified allocation controls")
    same(check["control"], execution)
    match = transfer.verify(before, actual, parent, body, new, execution)
    pages = views.translate(before, actual)
    same(check["images"], {k: p.document() for k, p in pages.items()})
    for k, page in pages.items():
        need(
            unpack(raw["page647-" + k + ".z"]) == page.program.code,
            "wrong executed page",
        )
    images = {k: sha(p.program.code) for k, p in pages.items()}
    tags = get(raw, "compiler648")
    build = get(raw, "built648")
    trial = get(raw, "before649")
    binary = build["binary"]
    need(
        digest(binary)
        and binary == trial["observers"]["trial"] == get(raw, "before648")["worker"],
        "unbound observer",
    )
    need(
        build["origin"] == sha(encode(tags))
        and check["source"] == tags["source"]
        and check["images"] == tags["images"]
        and trial["images"]["trial"] == images,
        "preflight changed",
    )
    need(
        new["image"] != old["image"]
        and new["code"] != old["code"]
        and new["registers"] == old["registers"] == 118
        and new["frame"] == new["stack"] == 0
        and new["other_sections"] == old["other_sections"]
        and get(raw, "begin632")["writer"]
        == get(raw, "begin646")["writer"]
        == get(raw, "final646")["writer"],
        "different program envelope",
    )
    return match, images, binary, new["image"]


def controls(raw):
    receipt = get(raw, "veto648")
    current = get(raw, "counters650")
    rows = get(raw, "checked649")
    veto = get(raw, "checked648")
    trial = get(raw, "before649")
    plan = get(raw, "forecasts649")
    recovery = get(raw, "remaining648")
    expected = get(raw, "before648")
    order = expected["order"]
    need(
        len(order) == len(set(order)) == 450
        and recovery["past"] == 448
        and recovery["allowed"] == order[448:] == ["foldbound3", "singlebound6"]
        and veto["remaining"] == sha(encode(recovery))
        and recovery["manifest"] == veto["manifest"]
        and recovery["prefix"]
        == sha(encode({k: veto["receipts"][k] for k in order[:448]})),
        "changed carried probes",
    )
    for name in order:
        probe = veto["receipts"][name]["evidence"]
        need(
            probe["confirmed"] is True
            and probe["observed"] == expected["interventions"][name]["claim"],
            "failed probe",
        )
        if name in terminal.LIMITS:
            index, count, end = terminal.expected(name)
            need(
                probe["before"] == index
                and probe["length"] == count
                and probe["terminal"] == sha(end)
                and digest(probe["prefix"]),
                "wrong width rejection",
            )
    same(current["counts"], plan["draft"]["inputs"])
    need(
        receipt["mutants"] == receipt["detected"] == 447
        and receipt["words"] == 48128
        and receipt["minimum"] >= 1
        and receipt["receipt"] == sha(encode(veto))
        and len(veto["receipts"]) == 450
        and veto["manifest"] == sha(encode(get(raw, "before648")))
        and trial["draft"] == plan["draft"]
        and trial["forecast"] == plan["stamp"] == inspector.DRAFT
        and len(rows["rows"]) == 56
        and current["order"] == rows["chain"]
        and rows["intent"] == current["seal"] == sha(encode(trial))
        and sum(current["detected"].values()) == 1070
        and len(current["outcomes"]) == 26
        and len(current["signatures"]) == 34
        and all(
            x[k] is False for x in (current, receipt, trial) for k in session.SHADOW
        ),
        "missing treatment controls",
    )
    return rows["end"]


def basis(raw, roots):
    trusted(raw, roots)
    gate = get(raw, "gate653")
    need(
        all(k in raw and sha(raw[k]) == v for k, v in gate["pins"].items()),
        "changed protocol",
    )
    need(
        all(k in raw and sha(raw[k]) == v for k, v in gate["basis"].items()),
        "changed inputs",
    )
    previous = get(raw, "witness641")
    need(
        all(k in raw and sha(raw[k]) == v for k, v in previous["data"].items()),
        "changed incumbent",
    )
    done = prior.replay(raw, *prior.registry.reconcile(raw))
    same(done, previous["observed"])
    approval = get(raw, "gate646")
    need(
        approval["proof"]["chain"] == done["chain"] == gate["parent"]
        and approval["proof"]["parent"] == gate["prior"] == sha(encode(done))
        and done["words"] == 87220224
        and max(get(raw, "complete640")["end"], get(raw, "forecast652")["end"])
        < approval["t"],
        "incomplete incumbent",
    )
    booked = get(raw, "calculus652")
    gaps = get(raw, "gaps653")
    need(
        sha(encode(booked)) == CLIP and sha(encode(gaps)) == GAPS, "unsealed preflight"
    )
    same(gate["basis"], booked["inputs"])
    stamps, facts = inspector.open_plan(raw)
    prices, table = inspector.shape_prices(raw)
    costs = inspector.effect(facts, prices)
    inventory = batch.order([s["jobs"] for s in stamps])
    same(inventory, get(raw, "forecast652")["inventory"])
    need(
        booked["costs"] == sha(encode(costs))
        and inventory["sequence"] == gaps["sequence"]
        and booked["layers"] == sha(encode(stamps))
        and len(table) == 34,
        "changed price model",
    )
    reused = 0
    for i, stamp in enumerate(stamps[87:]):
        old = get(raw, f"covered640-{i:03}")
        proof = stamp["proof"]
        need(
            old["response"] == proof["truth"] and old["words"] >= proof["words"],
            "unmatched original control",
        )
        reused += old["words"] - proof["words"]
    need(reused == 77107200 and digest(gate["domain"]), "unpriced carryover")
    minimum = controls(raw)
    derived, images, binary, program = transition(raw)
    same(
        gate,
        dict(
            pins=gate["pins"],
            domain=gate["domain"],
            prior=sha(encode(done)),
            parent=done["chain"],
            derived=derived,
            borrowed=reused,
            layers=sha(encode(stamps)),
            inventory=inventory,
            program=program,
            views=images,
            binary=binary,
            table=sha(unpack(raw["templates649.z"])),
            basis=booked["inputs"],
            performance=None,
            **session.SHADOW,
        ),
    )
    ready = get(raw, "ready653")
    t = ready["start"]
    need(type(t) is int and approval["t"] < minimum < t, "overlapping experiments")
    same(
        ready,
        dict(
            seed=sha(encode(gate)),
            start=t,
            views=images,
            binary=binary,
            domain=gate["domain"],
            time_domain="monotonic_ns",
            performance=None,
            **session.SHADOW,
        ),
    )
    same(get(raw, "session653"), ready)
    return ready, stamps, inventory, reused


def versions(raw, i):
    records = prior.chunk(raw, f"rows654-{i:03}.z")
    need(len(records) == 3, "unexpected record count")
    data, seal, monitors = records
    need(
        type(data) is str
        and data.isascii()
        and type(monitors) is list
        and all(type(x) is str and x.isascii() for x in monitors),
        "invalid archive",
    )
    return data.encode("ascii"), seal, [x.encode("ascii") for x in monitors]


def observe(raw, ready, stamps, inventory, reused):
    state = ready["seed"], ready["start"], set()
    costs = Counter()
    commitments = {}
    scope = []
    for i, stamp in enumerate(stamps):
        name = f"rows654-{i:03}.z"
        data, marker, monitors = versions(raw, i)
        state = session.layer(stamp, ready, *state, data, marker, monitors)
        commitments[name] = sha(raw[name])
        scope.append(sha(encode(marker)))
        costs["worker_ns"] += marker["elapsed_ns"]
        category = "primary" if i < 87 else "delta"
        costs[category + "_words"] += marker["words"]
        costs[category + "_commands"] += marker["children"]
        costs["unaffected"] += int(not stamp["jobs"])
        if i < 9:
            costs["pair55_words"] += marker["words"]
        for plan in stamp["jobs"]:
            costs[plan["kind"]] += 1
            costs["ctas"] += plan["ctas"]
            costs["in_bytes"] += plan["size"]
            costs["out_bytes"] += plan["bytes"]
    complete = get(raw, "complete653")
    end = complete["end"]
    order, clock, workers = state
    need(
        type(end) is int
        and end > clock
        and 0 < costs["worker_ns"] < end - ready["start"]
        and len(workers) == inventory["commands"] == 2678
        and len(stamps) == inventory["layers"] == 246
        and costs["ctas"] == inventory["blocks"]
        and costs["pair55_words"] == 8110080
        and costs["primary_commands"] == 2374
        and costs["delta_commands"] == 304
        and costs["primary_words"] == 48144384
        and costs["delta_words"] == 10113024
        and all(
            costs[k] == inventory[k] for k in ("unaffected", "in_bytes", "out_bytes")
        ),
        "unaccounted verification",
    )
    same(
        complete,
        dict(
            start=ready["start"],
            end=end,
            session=sha(encode(ready)),
            inputs=sha(encode(stamps)),
            result=order,
            inventory=inventory,
            **session.SHADOW,
        ),
    )
    return dict(
        words=inventory["words"],
        retained=reused,
        layers=len(stamps),
        workers=len(workers),
        counts=dict(costs),
        wall_ns=end - ready["start"],
        chain=order,
        receipts=sha(encode(commitments)),
        responses=sha(encode(scope)),
        timing_scope="isolated_cpu_worker",
        performance=None,
        **session.SHADOW,
    )
