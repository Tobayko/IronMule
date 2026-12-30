"""Audit refusal evidence, recipe identity, path decisions and numerical work."""

import json

from ironmule._experience_store import encode, sha

from . import dream_address552_counters as counters
from . import dream_address552_residual as progress
from . import dream_address552_screen as screen
from . import dream_study_cost as timings
from .dream_match import need
from .dream_pairs494_counters import get, same

ROOT = "3ce820ea479567713736ec42f59de125fbfbbbef"


def cost(raw):
    names = get(raw, "inventory552")
    observed = get(raw, "monitors552")
    pins = get(raw, "lock534")["pins"]
    skipped = []
    need(
        len(observed) == 531
        and names == sorted(set(names))
        and set(observed) == {k for k in names if k.endswith(".monitor")}
        and "built-address5331a.json" not in raw
        and pins["address5331a3.stderr"] == sha(raw["address5331a3.stderr"])
        and raw["address5331a3.stderr"].count(b"warning #177-D") == 8
        and b"unclean diagnostic" in raw["build533.err"],
        "incomplete stopped build",
    )
    for j in range(4):
        tag = "address5331a" + str(j)
        k = tag + ".monitor"
        report = observed[k]
        need(
            k in names
            and pins[k] == sha(report.encode())
            and len(report.splitlines()) == 2
            and report.endswith("\n"),
            "uncredited monitor altered",
        )
        start, exit_code = map(json.loads, report.splitlines())
        need(type(start["child-pid"]) is int and start["child-pid"] > 0, "invalid PID")
        same(exit_code, {"exit-code": 0})
        skipped.append(tag)
        names.remove(k)
        del observed[k]
    complete = raw | {
        "inventory552.json": encode(names) + b"\n",
        "monitors552.json": encode(observed) + b"\n",
    }
    receipt = timings.verified_cost(complete, "552", 527, 17)
    receipt["uncredited"] = skipped
    return receipt


def guard(raw):
    parent = get(raw, "lesson531")
    restored = get(raw, "restored532")
    origin = get(raw, "root532")
    account = get(raw, "account474")
    need(
        sha(encode(parent)) == restored["lesson"] == origin["tip"]
        and parent["trial"] == sha(raw["report531.json"])
        and restored["identity"]
        and restored["entries"] == 393
        and parent["next"] == restored["next"] == "pause"
        and not restored["launch"]
        and not origin["device"]
        and parent["required"]
        == "compare_paired_address_lifetimes_and_copy_dependencies"
        and not account["launch"]
        and account["release_cents"] == 0
        and len(account["sweeps"]) == 2
        and all(
            r["verified_shutdown"] and not r["launch"] and r["release_cents"] == 0
            for r in account["sweeps"]
        ),
        "unverified lineage or account",
    )
    retained = get(raw, "retained552")
    same(
        sorted(retained),
        sorted(
            [
                "build533.err",
                "build537.err",
                "trace541.err",
                "trial545.err",
                "trial547.err",
                "review550.err",
                "isolate552.err",
            ]
        ),
    )
    need(
        all(sha(raw[k]) == v[1] and v[1] != v[0] for k, v in retained.items()),
        "missing diagnostic",
    )
    for study, stopped, runs in (
        ("544", "545", ("single",)),
        ("546", "547", ("single", "pair")),
    ):
        intent = get(raw, "before" + stopped)
        clean = get(raw, "before549")
        same(intent["inputs"], clean["inputs"])
        need(
            intent["worker"] == get(raw, "built" + study)["binary"] != clean["worker"]
            and all(
                v == clean["interventions"][k]
                for k, v in intent["interventions"].items()
            )
            and "checked" + stopped + ".json" not in raw,
            "unrecorded observer change",
        )
        for path in runs:
            tag = "inspect" + stopped + "clean" + path
            step = get(raw, "result-" + tag)
            ticket = get(raw, "spent-" + tag)
            need(
                step["argv"] == sha(encode(["/bin198/host", "probe"]))
                and step["tag"] == tag
                and ticket["cpu"] == intent["worker"]
                and ticket["image"] == intent["interventions"]["clean" + path]["image"]
                and ticket["sha256"] == intent["inputs"][path]["batch"],
                "lost earlier worker",
            )
    need(
        get(raw, "result-inspect545cleansingle")["stdout"]
        == sha(b"rejected undefined sample=0 cta=0 pc=40 t=-1 line=41\n")
        and get(raw, "result-inspect547cleanpair")["stdout"]
        == sha(b"rejected missing-page-sentinel sample=-1 cta=-1 pc=-1 t=-1 line=0\n")
        and get(raw, "result-inspect547cleansingle")["stdout"]
        == get(raw, "result-inspect549cleansingle")["stdout"],
        "different controls on observer repair",
    )


def pack(raw):
    guard(raw)
    workers = cost(raw)
    outcome = screen.screens(raw, workers)
    coverage, mutants, view = counters.replay(raw)
    decisions = progress.replay(raw)
    next_move = decisions["all"]["next"]
    return {
        "source_tree": ROOT,
        "predecessor": sha(raw["report531.json"]),
        "previous_goal": get(raw, "lesson531")["required"],
        "compiler": "CUDA 12.8 / sm_86, offline",
        "reader": "Q4_K J8 K2048, gate/up before GLU",
        "target": "bounded_integer_address_reassociation",
        "workers": workers,
        "coverage": coverage,
        "mutations": mutants,
        "images": 120,
        "observations": 128,
        "decision": outcome,
        "binding": get(raw, "decision546")["binding"],
        "diagnosis": decisions,
        "comparisons": view["comparisons"],
        "vetoes": get(raw, "matched542")["veto"],
        "number_eligible": len(get(raw, "matched542")["eligible"]),
        "service": False,
        "grant": False,
        "g2": False,
        "next_experiment": next_move,
        "new_gpu_actions": 0,
        "usd": 0,
        "learning_advantage": False,
        "hardware_transfer": False,
        "adopt": False,
        "cause_confirmed": False,
        "device_execution": False,
        "ttft": None,
        "tokens_per_second": None,
        "vllm": None,
    }
