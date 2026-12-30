"""Reconstruct service, native and scheduling receipts before comparing timings."""

from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_cross as plan
from . import dream_cross_proof as proof
from . import dream_ready_review as common

p, need = plan.p, plan.need


def polling(wave, poll, route):
    fifo = wave["arrival"]
    jobs = wave["jobs"]
    initial = [jobs[k] for k in fifo[:7]]
    trailing = [jobs[k] for k in fifo[7:]]
    previous = max(j["ticks"][0] for j in initial)
    if route == "control":
        need(
            poll == [] and all(j["dispatch"] > previous for j in trailing),
            "control poll",
        )
        return
    need(
        type(poll) is list
        and len(poll) == 1
        and type(poll[0]) is list
        and len(poll[0]) == 4,
        "missing or repeated poll",
    )
    start, ready, n, chosen = poll[0]
    end = max(t["ticks"][0] for t in initial if t["first"] < wave["calls"][3][1])
    need(
        type(n) is int
        and n == 9
        and chosen is (route in ("paired", "separate"))
        and common.ordered(end, start, ready, wave["calls"][3][1])
        and all(
            common.ordered(start, t["dispatch"], ready, t["admit"]) for t in trailing
        ),
        "unproven poll boundary",
    )


def summarize(wave, clocks, topology):
    clients = wave["clients"]
    fifo = wave["arrival"]
    result = {}
    for name, group in (("leaders", fifo[:7]), ("followers", fifo[7:]), ("all", fifo)):
        for phase in ("first", "done"):
            result[name + "_" + phase] = max(
                clients[k][phase] - clients[k]["sent"] for k in group
            )
    result["duration"] = max(c["done"] for c in clients.values()) - min(
        c["sent"] for c in clients.values()
    )
    need(all(v > 0 for v in result.values()), "zero service time")
    late = [c for c in clocks if c["late"]]
    return {
        "axes": result,
        "queue": median(c["queue"] for c in late),
        "ttft": median(c["ttft"] for c in late),
        "compute_start": topology["first_follower_ns"] - clients[fifo[7]]["sent"],
        "tokens": sum(len(c["answer"]) for c in clients.values()),
        "topology": topology,
    }


def review_wave(wave, poll, spec, tasks, ref, tok, seen):
    name, direction, arm = spec
    need(
        encode([wave.get(k) for k in ("load", "direction", "arm")])
        == encode(list(spec))
        and wave.get("full") is True,
        "unexpected intervention",
    )
    # All real arms use the fully instrumented transport of the parent (F).
    # Common verification checks that transport. The actual arm and every
    # native call are independently bound to this experiment above and below.
    report = common.review_wave(
        {**wave, "arm": "F"}, (name, direction, "F", 7), tasks, ref, tok, seen
    )
    out = {"load": name, "direction": direction, "arm": arm, "errors": report["errors"]}
    if report["errors"]:
        return out
    topology = proof.validate(wave)
    polling(wave, poll, topology["route"])
    native = report["native"]
    need(
        native["prefill_pairs"] == topology["pairs"]
        and not native["mixed_ns"]
        and report["answers"] == 16,
        "wrong execution",
    )
    result = summarize(wave, report["clocks"], topology)
    need(
        result["tokens"] == 80 and result["compute_start"] > 0,
        "unexpected output or causal ordering",
    )
    return {**out, **result, "native": native}


def regrade(data, design, tok):
    need(
        encode(data)
        == encode(
            {
                **common.plan.native.header(data, p.trace.build.LIBS["ggml-cpu"]),
                "plan": sha(encode(design)),
                "reference": data["reference"],
                "waves": data["waves"],
                "stopped": data["stopped"],
            }
        ),
        "header",
    )
    enrollment = plan.enrollment()
    need(p.identity(enrollment) == design["reference"], "enrollment drift")
    refs = {}
    errors = {}
    for task, row in zip(enrollment, data["reference"], strict=True):
        k, digest, tokens, reason, verdict = row
        need(
            task.key == k
            and digest == sha(encode(p.render(tok, task)))
            and verdict == p.quality(tok, task, tokens, reason),
            "reference identity",
        )
        refs[k] = tokens
        if verdict != "correct":
            errors[k] = verdict
    expected = [(k, d, a) for k, d, order in plan.BLOCKS for a in order]
    seen = set()
    rows = []
    stopped = "reference" if errors else None
    for i, (wave, poll) in enumerate(data["waves"]):
        need(
            not stopped
            and i < len(expected)
            and wave["elapsed"] <= design["max_block_ns"],
            "extra or late wave",
        )
        spec = expected[i]
        tasks = plan.panel(*spec[:2])
        result = review_wave(wave, poll, spec, tasks, refs, tok, seen)
        rows.append(result)
        if result["errors"]:
            stopped = "quality"
    need(
        data["stopped"] == stopped and (stopped or len(rows) == len(expected)),
        "missing wave",
    )
    return {
        "reference": len(refs),
        "reference_errors": errors,
        "waves": rows,
        "http": len(seen),
        "stopped": stopped,
        **plan.DENY,
    }
