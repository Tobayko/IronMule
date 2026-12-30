"""Separate the pinned process recipe into compiler and execution roles.

The immutable post-run reader expected only the compiler sub-list.
Authorization, inputs and design always use the complete original bytes.
"""

from ironmule._experience_store import encode, sha

from . import dream_slots464_observed as previous
from .dream_match import need

study, pre, proof, veto = previous.study, previous.pre, previous.proof, previous.veto
same, docs = study.same, previous.docs
inspection = previous.inspection
PROTOCOL = "cbe84878a25b95781196f8aeac21afda936c1648a6df6d08b6ea67df2c1c48c9"
CATALOG = "87b2012960e39b3096c3e763aa9771871ccc18e2ee5ae509a280d10e20da11dd"


def compiler_view(raw, manifest):
    commands = manifest["args"]
    need(
        len(commands) == 4
        and commands[-1] == [pre.EXE]
        and [r[0].split("/")[-1] for r in commands[:3]] == ["cc1plus", "as", "ld"],
        "wrong command roles",
    )
    need(
        sha(raw["begin419b.json"]) == CATALOG
        and encode(manifest) + b"\n" == raw["begin419b.json"],
        "different command manifest",
    )
    compiler = {**manifest, "args": commands[:3]}
    return {**raw, "begin419b.json": encode(compiler) + b"\n"}


def credit(raw, evidence, programs, probes, spec):
    view = compiler_view(raw, study.get(raw, "begin419b"))
    start = evidence["freeze"]["t"]
    need(spec["syntax"] == CATALOG, "different command contract")
    ledger = pre.controls.Ledger(
        {k + ".monitor": v.encode("ascii") for k, v in evidence["monitors"].items()}
    )
    end = study.compiler(view, evidence, ledger, start)
    values = previous.observe(view, evidence, programs, probes, spec, ledger, end)
    need(
        view["begin419b.json"] != raw["begin419b.json"]
        and sha(raw["begin419b.json"]) == CATALOG,
        "recipe changed",
    )
    return ledger, values


def replay(raw):
    need(
        sha(raw["roles464.md"]) == PROTOCOL
        and sha(raw["diagnostic464.log"])
        == "4f65f9c06a633d42efd11a77d6a92dddd9aaf7c272f8971d154b8a1cb650ce77"
        and b"(wrong compilation stages)" in raw["diagnostic464.err"],
        "missing receipt history",
    )
    programs, probes, spec = study.plan(raw)
    evidence = docs(raw)
    results = study.get(raw, "result463")
    freeze = evidence["freeze"]
    same(freeze["design"], spec)
    start = freeze["t"]
    need(proof.index(start) and start > results["last"], "overlapping PTX stage")
    ledger, (last, data, markers, bad) = credit(raw, evidence, programs, probes, spec)
    arms = {
        arm: previous.summarize(
            arm,
            values,
            programs[arm],
            results["programs"][arm],
            evidence["diagnostic"]["freeze"]["study"]["order"][arm],
        )
        for arm, values in data.items()
    }
    workers = len(ledger.elapsed)
    need(
        workers == len(ledger.workers) == 93 + len(probes)
        and set(ledger.monitors) == set(ledger.elapsed),
        "incomplete supervisor evidence",
    )
    return {
        "compiler_stages": 9,
        "job_commands": len(evidence["steps"]),
        "role_correction": PROTOCOL,
        "repaired": evidence["resume"]["freeze"]["repair"]["logic"],
        "interrupted": 2,
        "strict_rejection": "arithpj8x4",
        "blocked": list(veto.BLOCKED),
        "retried_successes": 0,
        "programs": arms,
        "workers": workers,
        "last": last,
        "parts": len(arms) * 4,
        "fused": sum(row["fused"] for row in arms.values()),
        "descriptors": spec["descriptors"]["cases"] * len(arms),
        "markers": {k: x["values"] for k, x in markers.items()},
        "faults": bad,
        "regular_values": sum(
            row["fused"] for row in arms.values() if not row["diagnostic_only"]
        ),
        "diagnostic_values": sum(
            row["fused"] for row in arms.values() if row["diagnostic_only"]
        ),
        "missed_predictions": [k for k, x in bad.items() if not x["forecast_exact"]],
        "vetoed": [k for k, x in arms.items() if not x["strict"]],
        "cpu_worker_elapsed": sum(ledger.elapsed.values()),
        "device_execution": False,
        "service": False,
        "throughput": None,
        "adopt": False,
        "g2": False,
    }
