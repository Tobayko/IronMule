"""Verify the anchored four-command recipe and the unchanged 96 records."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_fragments475_checks as original
from .dream_match import need

study, gen, pre, proof = original.study, original.gen, original.pre, original.proof
docs, same, observe, prior, summarize = (
    original.docs,
    original.same,
    original.observe,
    original.prior,
    original.summarize,
)
tr = study.tr
get, interval, body_limits = study.get, study.interval, study.body_limits


def compiler(raw, docs, ledger, anchor):
    need(
        sha(raw["begin419b.json"])
        == "87b2012960e39b3096c3e763aa9771871ccc18e2ee5ae509a280d10e20da11dd"
        and sha(raw["repair475.md"])
        == "729010e380798410889c758fe062a65dcd18799bc075b364506682740a6940d4"
        and sha(Path(original.__file__).read_bytes())
        == "86a519db145d128f0a26c3bf6ff98d20f82b5a76015b20852e3ff8e1b14c07ef"
        and sha(Path(study.__file__).read_bytes())
        == "cfe6fdcadcd5459a3a28bce002317765aed807ebcdf32344cf01177e353d2bf2"
        and sha(raw["numeric475.py"])
        == "0c0470fc618084dd2ba9eff0e54e39e8d3ee6132cfc24e0f2b21197d82bad8f8",
        "unbound recovery",
    )
    stages = docs["compile"]
    build = docs["built"]
    asm = proof.prior.prior._bound(raw["assembly475.z"])
    need(
        body_limits(asm) == build["asm"]
        and proof.digest(build["object"])
        and proof.digest(build["binary"])
        and build["source"] == sha(encode(docs["freeze"])),
        "different verifier",
    )
    recipe = get(raw, "begin419b")["args"]
    need(
        len(recipe) == 4 and recipe[3] == [pre.EXE] == ["/bin198/host"],
        "different executable",
    )
    args = recipe[:3]
    need(len(stages) == len(args) == 3, "wrong compilation stages")
    old = anchor
    for i, (job, argv) in enumerate(zip(stages, args, strict=True)):
        elapsed = ledger.accept(job["worker"], "check475cc" + str(i), argv)
        old = interval(job, old, elapsed)
    need(proof.index(build["end"]) and build["end"] > old, "uncommitted build")
    return build["end"]


def replay(raw):
    programs, probes, spec = study.plan(raw)
    evidence = docs(raw)
    results = study.get(raw, "result474")
    freeze = evidence["freeze"]
    same(freeze["design"], spec)
    start = freeze["t"]
    need(proof.index(start) and start > results["last"], "overlapping PTX stage")
    ledger = pre.controls.Ledger(
        {k + ".monitor": v.encode("ascii") for k, v in evidence["monitors"].items()}
    )
    end = compiler(raw, evidence, ledger, start)
    routes = study.routes.unpack(raw["routes475.z"], evidence["steps"])
    last, data, markers, bad = observe(
        evidence, programs, probes, spec, ledger, end, routes
    )
    witnesses = {}
    for k, records in data.items():
        names = {v["route"] for v in records.values()}
        if k in markers:
            names.add(markers[k]["route"])
        need(len(names) == 1, "unequal dynamic operands")
        witnesses[k] = study.routes.check(
            routes[names.pop()],
            programs[k],
            k,
            records[4]["details"]["extra_words_per_cta"],
        )
    owners = {k: d["owner"] for k, d in spec["inputs_by_arm"].items()}
    common = prior(raw, programs, spec)
    need(not set(data).intersection(common), "double replay")
    data.update(common)
    need(set(data) == set(owners.values()), "missing representatives")
    arms = {}
    for k, root in owners.items():
        ref = (
            results["programs"][k]
            if k in gen.ARMS
            else {
                "values": 835584,
                "counters": study.get(raw, "attest446")["programs"][k]["counters"],
            }
        )
        arms[k] = {"owner": root, **summarize(k, data[root], programs[k], ref)}
    workers = len(ledger.elapsed)
    need(
        workers == len(ledger.workers) == 31 + 5 * len(spec["measure"])
        and set(ledger.monitors) == set(ledger.elapsed),
        "incomplete supervisor evidence",
    )
    return {
        "programs": arms,
        "witnesses": witnesses,
        "workers": workers,
        "last": last,
        "distinct_new": len(spec["measure"]),
        "executed": spec["measure"],
        "parts": len(spec["measure"]) * 4,
        "fused": sum(arms[k]["fused"] for k in spec["measure"]),
        "descriptors": spec["descriptors"]["cases"] * len(spec["measure"]),
        "markers": {k: x["values"] for k, x in markers.items()},
        "faults": bad,
        "missed_predictions": [k for k, x in bad.items() if not x["forecast_exact"]],
        "vetoed": [k for k in gen.ARMS if not arms[k]["strict"]],
        "cpu_worker_elapsed": sum(ledger.elapsed.values()),
        "device_execution": False,
        "service": False,
        "throughput": None,
        "adopt": False,
        "g2": False,
    }
