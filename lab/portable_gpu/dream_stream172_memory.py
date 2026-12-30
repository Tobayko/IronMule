"""Retain numerical holdout errors and veto duplicate expert grouping."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_place168_memory as prior
from . import dream_stream169 as test
from . import dream_stream170 as gate
from . import dream_stream171 as study
from . import dream_stream171_scope as scope_check
from .dream_match import need

p = prior.p
source = prior.source
PARENT = "58873342dd7a7fa119b63c7163cb58d2646eba27727d6c9db9d540bc89da0732"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    k: prior.PINS[k] for k in ("study167.json", "topology166.json", "receipts166.json")
}
PINS = {
    "pre169.md": "8db310528fcc36c78b6fe7976aa732d57197e335c1bfa6bb23803a173e28bda0",
    "plan169.json": "3af1e326897236bf6e8325e4592054a9260c47df6da1c6a3a7bcb096f7b58bcb",
    "check.txt": "a6a402c09c7c9e7b3b3adf361869f94b5ad0a2306224f4bc9fa9b3b153ef95ac",
    "fit.txt": "7782a8acd8353e2450b0f9234f13004a5f14edc274d959dc753455fcd31209a7",
    "blind.txt": "ffb83d9c011875900d7ced735987af120cfbc5af83fafe5318b3cdc30331eb07",
    "receipts169.json": "240f48663e6b9220374ca0772049265bc4c2479957f76790372bd17fcdc6171f",
    "forecast.json": "94ad2fce5fd3c5146702f60aded7e4cadf0b3bef9a4bb4e06684f0075223fa6f",
    "study171.json": "a4d5133c312ea58c203f44dbcc3b189a5b06204a9052aa3bc0d0333cab14c748",
    "scope171.json": "4587ba25b84b6d323e72c2d9b864fd4ca32324558eeeb7d71728614c66578445",
    "binding.json": "e64fb7985a81f0ed6bb4e6c235ceac89e4584b31a47f6605d7b66c08c5aaa075",
    "lesson168.json": "bdcd680ddff2f964b6216247f14b6efd45cc4644b7137a19ad0f795b2756bf4d",
    "stock.json": "7f5e7be4487baa48d9a3000858f0c9ee84b354590e5a4bf3af82eb263e09b3b6",
    "routed.json": "69d20051ac17a1ee94fe6cd8e6bdedc32ac1baef3e984e527229e0653348a15c",
    "split.json": "81c760de74cb352f51a6082da231f7330ee4a957a962b4fe163a1ed46fc908ff",
    "reference.json": "796130257fd7701bfb9094dbf61b563719320b9894b56f35e65aa5e55c321f7a",
    "assessment.json": "73282bd6d9e727227597faeaff5949505dba748c67afaba1e73da29354855df6",
}
OTHER = {
    "lab/portable_gpu/dream_stream169.cpp": "a4dada05842b478ac3fb23ffa30a911577acb3017d901deb926a9efe8942e966",
    "tests/engine/test_dream_stream169.py": "b3e3aca354d47ea1834728c26f89602f22e185cc85d6c25dbdfb3e8e7743f116",
    "lab/portable_gpu/dream_ggml161.hpp": "5810103088f3af317d976cbf8655d67fa2cd0551e1c7c35848ada9c5fb71caac",
    "lab/portable_gpu/dream_worker160.hpp": "ebed44695b5ff9687fd33ce6b2c4667ec45b87d321a69809d6bae05b8b7971ce",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def refusals(raw):
    """Reject structural changes independently of the outer archive digests."""
    lines = raw.splitlines(keepends=True)

    def change(n, index, value):
        cols = lines[n].split()
        cols[index] = str(value).encode()
        return b" ".join(cols) + b"\n"

    edits = {
        "crossed": {1: lines[2], 2: lines[1]},
        "duplicate": {2: lines[1]},
        "missing_prime": {0: b""},
        "seed": {1: change(1, 1, 1)},
        "order": {1: change(1, 4, 0)},
        "output": {1: change(1, 7, 0)},
        "address": {1: change(1, 6, 0)},
        "worker": {1: change(1, 11, 0)},
        "same_core": {1: change(1, 21, 0)},
        "call_count": {1: change(1, 13, 1)},
        "mode": {1: change(1, 5, 0)},
        "overlap": {1: change(1, 8, 1)},
        "monotone": {1: change(1, 15, 0)},
        "duplicate_exit": {len(lines) - 1: lines[-1] + lines[-1]},
        "shutdown": {len(lines) - 1: b""},
    }
    for name, e in edits.items():
        bad = b"".join(e.get(k, line) for k, line in enumerate(lines))
        need(bad != raw, "ineffective fault")
        try:
            gate.parse(bad, "blind")
        except ValueError:
            continue
        raise ValueError("unrejected fault " + name)
    return sorted(edits)


def attest(raw, receipts):
    """The blind run must depend on both earlier receipts and the frozen forecast."""
    need(
        receipts["source"]
        == test.SOURCE
        == sha(Path(test.__file__).with_suffix(".cpp").read_bytes())
        and receipts["includes"] == test.old.hook.INCLUDES
        and receipts["libs"]
        == {
            "/libs/lib" + k + ".so.1": test.old.hook.native.LIBS[k]
            for k in ("ggml-cpu", "ggml-base")
        },
        "changed driver or library",
    )
    for field, digests in (("objects", test.OBJECTS), ("images", test.IMAGES)):
        need(
            {k: v["digest"] for k, v in receipts[field].items()} == digests
            and all(min(v["ns"], v["bytes"]) > 0 for v in receipts[field].values()),
            "changed build",
        )
    need(set(receipts["stages"]) == set(test.CASES), "missing session")
    previous = {}
    counts = {}
    for name in test.CASES:
        log = receipts["stages"][name]
        data = raw[name + ".txt"]
        mode = "checked" if name == "check" else "native"
        if name == "blind":
            previous["forecast"] = PINS["forecast.json"]
        start = {
            "mode": mode,
            "binary": test.IMAGES[mode],
            "schedule": test.schedule(name).decode(),
            "prior": PINS["pre169.md"],
            "previous": previous,
        }
        end = log["end"]
        need(
            encode(log["start"]) == encode(start)
            and end["ns"] > 0
            and encode(end)
            == encode(
                {
                    "ns": end["ns"],
                    "start": sha(encode(start) + b"\n"),
                    "stdout": sha(data),
                    "stderr": sha(b""),
                    "children": [0],
                }
            ),
            "broken execution chain",
        )
        previous[name] = sha(encode(end) + b"\n")
        rows = gate.parse(data, name)
        counts[name] = len(rows)
        # Recheck joint feasibility across the session as well as local bounds.
        stamps = [[int(v) for v in line.split()[1:]] for line in data.splitlines()[:-1]]
        need(
            all(
                gate.trace.clock_valid(
                    [h[j : j + 3] for h in stamps for j in (i, i + 3)]
                )
                for i in (13, 22)
            ),
            "session clock infeasible",
        )
    need(counts == {"check": 6, "fit": 144, "blind": 192}, "missing panel")
    return counts


def reconcile(raw):
    need({k: sha(v) for k, v in raw.items()} == PINS | INPUTS, "unbound study")
    need(
        all(
            sha((Path(__file__).parents[2] / name).read_bytes()) == digest
            for name, digest in OTHER.items()
        ),
        "changed supporting source",
    )

    def parse(name):
        return source.PARSE(raw[name + ".json"])

    parent = parse("lesson168")
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["required"]
        == "independent_fixed_work_arithmetic_vs_streaming_diagnostic"
        and not any(parent[k] for k in p.plan.DENY)
        and parent["trial"] == parse("receipts166")["stages"]["run"]["record"]["digest"]
        and parent["scope"]["guest"] == INPUTS["topology166.json"]
        and parent["observation"] == parse("study167")["all"],
        "missing veto",
    )
    need(
        parse("plan169") == {k: test.schedule(k).decode() for k in test.CASES},
        "changed scope",
    )
    receipts = parse("receipts169")
    counts = attest(raw, receipts)
    report = study.audit(raw["fit.txt"], raw["blind.txt"], parse("forecast"))
    need(encode(report) + b"\n" == raw["study171.json"], "changed analysis")
    mapping = scope_check.bridge(raw, parse("binding"))
    need(encode(mapping) + b"\n" == raw["scope171.json"], "invalid transfer")
    return mapping, counts, report, refusals(raw["blind.txt"]), receipts


def diagnose(reports):
    mapping, counts, report, rejected, receipts = reports
    observed = {k: series["summary"] for k, series in report["series"].items()}
    cases = [x for s in report["series"].values() for x in s["groups"]]
    need(
        len(cases) == 28
        and all(
            not row["combined"]["potential_extra_adjacent"] for row in mapping["cases"]
        ),
        "invalid work",
    )
    outcomes = report["scores"]
    failed = [k for k, x in outcomes.items() if not x["lower_error"]]
    parts = {}
    for k, s in report["series"].items():
        rows = s["rows"][1::2]
        parts[k] = {
            f: sum(x[f] for x in rows)
            for f in ("prepare", "parallel", "before", "wall", "after")
        }
        need(
            parts[k]["parallel"]
            == sum(parts[k][f] for f in ("before", "wall", "after")),
            "wall mismatch",
        )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["blind.txt"],
        "level": "isolated_real_cpu_gemv_synthetic_tensors",
        "scope": {
            "libraries": receipts["libs"],
            "native": test.SOURCE,
            "cases": PINS["plan169.json"],
        },
        "hypothesis": "shorter_weight_reuse_distance_reduces_worker_and_wall_time",
        "observation": observed,
        "forecast": report["forecast"],
        "loss": outcomes,
        "rows": counts,
        "forecast_rejected": failed,
        "skip": ["reorder_already_grouped_cpu_experts"],
        "historical_scope": mapping,
        "metric_deltas": cases,
        "partition_ns": parts,
        "integrity_refusals": rejected,
        "process_ns": {k: v["end"]["ns"] for k, v in receipts["stages"].items()},
        "unresolved": [
            "data_supply_vs_execution",
            "charged_time_outlier",
            "model_transfer",
            "gpu_effect",
            "http_effect",
        ],
        "training_labels": 0,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "audit_actual_gpu_expert_routing_and_reuse_before_any_transfer",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "place168_memory",
        "stream169",
        "stream170",
        "stream171",
        "stream171_scope",
        "stream172_memory",
        "ggml161",
        "ggml161_build",
        "ggml162",
        "charge117",
        "native_cpu",
        "expert110_split",
        "expert110_check",
        "expert110_memory",
        "expert110_profile",
        "reap115",
        "inner105_sandbox",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "place168_lesson")
        proof = p.plan.record(db, "place168_evidence")
        need(
            parent
            and proof
            and parent["dependencies"][0] == proof["id"]
            and sha(encode(parent["payload"])) == PARENT
            and proof["payload"]["pins"] == prior.PINS
            and all(db.read_artifact(proof["id"], k) == raw[k] for k in INPUTS),
            "missing previous study",
        )
        tip = parent
        for key in ("stream172_evidence", "stream172_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "stream172_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "stream172_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["blind.txt"] and encode(identity) == encode(INPUTS),
        "foreign experiment",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "diagnostic_only": tip["required"],
        "avoid": digest,
        "skip": tip["skip"],
        "forecast_rejected": tip["forecast_rejected"],
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": 0,
        **p.plan.DENY,
    }
