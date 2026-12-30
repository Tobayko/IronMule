"""One fixed CPU enrollment for the asynchronous worker admission study."""

import argparse
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_native98_memory as prior

p, need = prior.p, prior.need
base, proof = prior.plan.base, prior.plan.proof
PIN = "e46969602ce3a81b2e577647387bf2f8b18df1c6bcc8958d953189e45d010b9c"
PARENT = "1cc4a106fa7a419106c1728b6711b31a2b40e8d7a15ad1d3263232ee8fd2abd9"
SCHEDULE = ("ABXC", "XACB", "BCAX", "CXBA")
CASES = "IREMS"
GROUPS = {"I": (0, 1), "R": (0, 1), "E": (0, 1), "M": (2, 3), "S": (4,)}


def tasks(panel):
    need(type(panel) is int and panel in range(4), "unknown panel")
    result = []
    for i, width in enumerate((149, 149, 55, 26, 149)):
        n = 5 * panel + i
        t = p.ready.task("repeat", 3, min(width, 55), 5)
        answer = str(71273 + 137 * n)
        prefix = (
            "Context: " + "This is an example. " * 18 + "End\n\n"
            if width == 149
            else ""
        )
        result.append(
            p.ready.trace.prompts.Task(
                f"{1000 + n}.{width}.5",
                prefix + t.prompt.replace(t.expected, answer),
                answer,
                12,
            )
        )
    return result


def group(panel, case):
    return [tasks(panel)[i] for i in GROUPS[case]]


def specs(first):
    for panel in (0, 1) if first else (2, 3):
        for i, case in enumerate(CASES if panel % 2 == 0 else CASES[::-1]):
            yield panel, case, SCHEDULE[(panel + CASES.index(case)) % 4]


def mandate():
    jobs = [j for panel in range(4) for j in tasks(panel)]
    earlier = [j for panel in range(4) for j in prior.plan.tasks(panel)]
    for k in ("key", "prompt", "expected"):
        need(
            len({getattr(t, k) for t in jobs} - {getattr(t, k) for t in earlier}) == 20,
            "overlapping inputs",
        )
    return {
        "scope": p.scope(
            "pipe99_plan",
            "native98_memory",
            "stream_reference",
            "ready",
            "ready_trial",
            "wave_worker",
        ),
        "parent": PARENT,
        "protocol": PIN,
        "tasks": p.ready.identity(jobs),
        "train": [list(r) for r in specs(True)],
        "held": [list(r) for r in specs(False)],
        **p.plan.DENY,
    }


def deps(db):
    rows = [
        p.plan.record(db, "native98_" + k)
        for k in ("lesson", "evidence", "fit", "claim")
    ]
    lesson = rows[0]
    need(
        all(rows)
        and sha(encode(lesson["payload"])) == PARENT
        and lesson["dependencies"] == [x["id"] for x in rows[1:]]
        and lesson["payload"]["requires_distinct_execution"] is True
        and lesson["payload"]["selection_prior"] is None
        and all(lesson["payload"][k] is False for k in p.plan.DENY),
        "missing V98 retirement",
    )
    return [lesson["id"], rows[1]["id"]]


def verify(data):
    jobs = [j for panel in range(4) for j in tasks(panel)]
    need(
        set(data) == {"cpu", "ids", "scope", "reference", "expect", "stops", "vocab"}
        and data["scope"] == sha(encode(mandate()))
        and encode(data["cpu"])
        == encode(prior.plan.prior.prior.archive.read("serial")["cpu"])
        and data["ids"].keys()
        == data["expect"].keys()
        == data["reference"].keys()
        == {j.key for j in jobs}
        and encode(data["stops"]) == encode([248044, 248046, 248063, 248064, 248065])
        and type(data["vocab"]) is int
        and data["vocab"] == 248320,
        "changed enrollment",
    )
    for j in jobs:
        ids = data["ids"][j.key]
        tokens = data["expect"][j.key]
        r = data["reference"][j.key]
        need(
            len(ids) == int(j.key.split(".")[1])
            and len(tokens) == 5
            and all(type(t) is int and 0 <= t < data["vocab"] for t in [*ids, *tokens])
            and not set(tokens).intersection(data["stops"])
            and r[2][-1] in data["stops"]
            and encode(r)
            == encode([j.key, sha(encode(ids)), [*tokens, r[2][-1]], "eos", "correct"]),
            "serial mismatch",
        )
    need(len({r[1] for r in data["reference"].values()}) == 20, "reused serial job")


def enroll(model, store, folder):
    proof.pinned(folder, "protocol.md", PIN)
    fixed = mandate()
    cpu = base.ref.environment(model)
    need(
        encode(cpu) == encode(prior.plan.prior.prior.archive.read("serial")["cpu"]),
        "hardware drift",
    )
    jobs = [t for panel in range(4) for t in tasks(panel)]
    with p.locked(store) as db:
        p.claim(db, "pipe99_serial_claim", fixed["scope"], fixed, deps(db))
    with base.ref.backend(model) as (bridge, tok):
        data = {
            "scope": sha(encode(fixed)),
            "cpu": cpu,
            "vocab": tok.n_vocab,
            "stops": list(tok.eos_token_ids),
            "ids": {j.key: p.ready.render(tok, j) for j in jobs},
            "expect": {j.key: tok.encode(j.expected) for j in jobs},
        }
        rows = base.trial.reference(bridge._engine, tok, jobs)
        data["reference"] = {r[0]: r for r in rows}
    need(
        cpu == base.ref.environment(model) and fixed == mandate(),
        "changed serial setup",
    )
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("model", "store", "folder"):
        cli.add_argument("--" + arg, type=Path, required=True)
    data = enroll(**vars(cli.parse_args()))
    print(encode(data).decode(), flush=True)
    verify(data)
