"""Fresh heterogeneous jobs, enrolled once under the original local CPU authority."""

import argparse
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_fork_plan as prior

p, base, need, proof = prior.p, prior.base, prior.need, prior.proof
PIN = "d4ba5acdd5f91250abe4e40e5b5d053c4452a9eb73ba47fcb3aaa78fad2a2bdb"
PARENT = "33074666593c997a44f19e599408549415507efa5dbfcfac03f3556fdcfa4ac3"
TRAIN = ((0, 16), (0, 7), (1, 7), (1, 16))
HELD = ((2, 7), (2, 16), (3, 16), (3, 7))


def tasks(panel):
    need(type(panel) is int and panel in range(4), "unknown panel")
    jobs = []
    short = 0
    for i, source in enumerate(base.tasks(0)):
        n = panel * 16 + i
        width = int(source.key.split(".")[1])
        if width == 55:
            t = base.cross.p.task("repeat", 3, width, 5)
            answer = str(95317 + 31 * n)
            prompt = t.prompt.replace(t.expected, answer)
        else:
            answer = str(56 + 11 * panel + short)
            prompt = (
                f"Repeat the following number {answer}. Reply with the number only."
            )
            short += 1
        jobs.append(
            p.ready.trace.prompts.Task(
                f"{900 + n}.{width}.{len(answer)}", prompt, answer, 12
            )
        )
    need(short == 11 and len(jobs) == 16, "unexpected workload")
    return jobs


def mandate():
    jobs = [j for panel in range(4) for j in tasks(panel)]
    earlier = (
        [t for i in range(4) for t in prior.tasks(i)]
        + prior.prior.register()[0]
        + base.tasks(0)
        + base.tasks(1)
    )
    for k in ("key", "prompt", "expected"):
        need(
            len({getattr(t, k) for t in jobs} - {getattr(t, k) for t in earlier}) == 64,
            "overlapping inputs",
        )
    return {
        "scope": p.scope(
            "native98_plan",
            "fork_plan",
            "factor_plan",
            "barrier_setup",
            "stream_reference",
            "ready_trial",
            "ready",
            "cross",
            "wave_worker",
            "credit_result",
        ),
        "parent": PARENT,
        "plan": PIN,
        "roster": p.ready.identity(jobs),
        "train": [list(x) for x in TRAIN],
        "held": [list(x) for x in HELD],
        **p.plan.DENY,
    }


def deps(db):
    rows = [
        p.plan.record(db, "fork_" + k) for k in ("lesson", "evidence", "fit", "resume")
    ]
    lesson = rows[0]
    need(
        all(rows)
        and sha(encode(lesson["payload"])) == PARENT
        and lesson["dependencies"] == [x["id"] for x in rows[1:]]
        and lesson["payload"]["next_observation"] == "native_decode_return"
        and lesson["payload"]["probe_before_first"] is True
        and all(lesson["payload"][k] is False for k in p.plan.DENY),
        "missing before-first authority",
    )
    return [lesson["id"], rows[1]["id"]]


def verify(data):
    jobs = [j for panel in range(4) for j in tasks(panel)]
    ids = data["ids"]
    need(
        set(data) == {"cpu", "ids", "scope", "reference", "expect", "stops", "vocab"}
        and data["scope"] == sha(encode(mandate()))
        and encode(data["cpu"]) == encode(prior.prior.archive.read("serial")["cpu"])
        and ids.keys()
        == data["expect"].keys()
        == data["reference"].keys()
        == {j.key for j in jobs}
        and encode(data["stops"]) == encode([248044, 248046, 248063, 248064, 248065])
        and type(data["vocab"]) is int
        and data["vocab"] == 248320,
        "changed CPU enrollment",
    )
    for j in jobs:
        k = j.key
        tokens = data["expect"][k]
        r = data["reference"][k]
        need(
            type(ids[k]) is list
            and len(ids[k]) == int(k.split(".")[1])
            and type(tokens) is list
            and len(tokens) == len(j.expected)
            and all(
                type(t) is int and 0 <= t < data["vocab"] for t in (*ids[k], *tokens)
            )
            and not set(tokens).intersection(data["stops"])
            and r[2][-1] in data["stops"]
            and encode(r)
            == encode([k, sha(encode(ids[k])), [*tokens, r[2][-1]], "eos", "correct"]),
            "serial enrollment failed",
        )
    need(len({r[1] for r in data["reference"].values()}) == 64, "reused serial job")


def enroll(model, store, folder):
    proof.pinned(folder, "protocol.md", PIN)
    fixed = mandate()
    cpu = base.ref.environment(model)
    need(
        encode(cpu) == encode(prior.prior.archive.read("serial")["cpu"]),
        "hardware drift",
    )
    jobs = [t for panel in range(4) for t in tasks(panel)]
    with p.locked(store) as db:
        p.claim(db, "native98_serial_claim", fixed["scope"], fixed, deps(db))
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
