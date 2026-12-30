"""Regrade cumulative HTTP archives once and project their paired clocks."""

import tempfile
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_noise as plan
from . import dream_parent_replay as origin
from . import generation_bundle as bundle
from . import paired_35b, paired_watch

need = plan.need
ARMS = ("A", "B", "AA")
LOADS = ("2", "4", "8", "16", "aggregate")
METRICS = ("ttft_p95_ms", "latency_p95_ms", "output_tps")
LAST = "b4f25b5d6ef503c99c5713b9a874f216c1821840f3c728e9697af8de3923c458"


def period(data, verdict, seed, order):
    need(
        data["seed"] == verdict["seed"] == seed
        and verdict["order"] == ",".join(order)
        and tuple(arm["name"] for arm in data["arms"]) == tuple(order),
        "period mismatch",
    )
    measured = {}
    for arm in data["arms"]:
        waves = arm["result"]["quality_waves"]
        times = waves[-1]["requests"]
        need([r["prompt_tokens"] for r in times] == [55, 26], "mixed pair")
        quality = paired_35b._metrics(waves)
        k = arm["name"]
        need(
            all(quality[m] == v for m, v in verdict["quality"][k].items()),
            "quality regrade",
        )
        measured[k] = {
            **{f"mixed.{m}": quality[m] for m in METRICS},
            "55.ttft_ms": times[0]["ttft_ms"],
            "26.ttft_ms": times[1]["ttft_ms"],
        }
    triples = {k: [measured[a][k] for a in ARMS] for k in measured["A"]}
    for load in LOADS:
        for metric in METRICS:
            rec = verdict["performance"][load][metric]
            triples[f"{load}.{metric}"] = [rec[k] for k in ("A", "candidate", "AA")]
    present = ["output_tps" in verdict["quality"][k] for k in ARMS]
    need(len(set(present)) == 1, "mixed criteria")
    return {
        "seed": seed,
        "order": verdict["order"],
        "values": triples,
        "mixed_tps_gated": present[0],
    }


def project(path, pin, parents, *, external=False):
    """The first trial is the qualified G1. Only actual later attempts enter this set."""
    with tempfile.TemporaryDirectory() as work:
        root = Path(work) / "verified"
        result = bundle.unpack(path.absolute(), root, pin)
        first, *following = bundle._folders(root)
        need(
            following
            and result["promotions"] == 1
            and result["answers"] == 636 * (1 + len(following))
            and all(t["answers"] == 636 for t in result["trials"]),
            "incomplete series",
        )
        base = bundle._json(first / "archive.json")
        scope = base["scope"]
        parent = sha(encode(base))
        device = scope["hardware"]["device_sha256"]
        need(
            base["champion"] is None
            and bundle._json(first / "verdict.json")["passed"] is True
            and scope["hardware"]["gpu"] == "NVIDIA RTX A6000"
            and all(
                scope[k] == v
                for k, v in parents[0]["cohort"].items()
                if k != "generated_sha256"
            ),
            "scope",
        )
        if external:
            need(
                device not in {p["device"] for p in parents},
                "external device contamination",
            )
        else:
            need(
                any(
                    p["observation"] == parent
                    and p["device"] == device
                    and p["watcher"] == "passed"
                    for p in parents
                ),
                "unknown G1",
            )
        attempts = []
        for folder in following:
            a = bundle._json(folder / "archive.json")
            v = bundle._json(folder / "verdict.json")
            need(
                a["champion"] == scope
                and v["status"] == "veto"
                and v["passed"] is False,
                "not a rejected child",
            )
            periods = [
                period(*args)
                for args in zip(
                    a["rounds"],
                    v["rounds"],
                    paired_35b.SEEDS,
                    paired_watch.ORDERS,
                    strict=True,
                )
            ]
            attempts.append(
                {"trial": sha(encode(a)), "rounds": periods, "status": v["status"]}
            )
    return {"bundle": pin, "parent": parent, "device": device, "attempts": attempts}


def extract(root, pins):
    parents = origin.load()
    origin.parent.analyze(parents)
    result = {}
    for part in ("main", "separate"):
        result[part] = []
        for name, pin in sorted(pins[part].items()):
            directory = (
                root / name / ("pilot/observation" if part == "main" else "analysis")
            )
            filename = "g2.zip" if name in ("mixed-35b", "a6000-retest") else "last.zip"
            result[part].append(
                project(directory / filename, pin, parents, external=part == "separate")
            )
    return result
