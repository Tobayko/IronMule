"""One enrolled set of cold model inputs and its unmodified CPU baseline."""

import argparse
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_pipe99_memory as prior
from . import dream_strip100_native as native

p, need = prior.p, prior.need
base, proof = prior.plan.base, prior.plan.proof
PIN = "9a75574b4f3de11c4f317d898c2d2ab905b396f0b44f50443ba07e835f6123be"
KERNEL = "14cc42e25ce30dcb33ac1399c533f52ceba453cde347c418edd4c4d46eb704f5"
PARENT = "8e64c6d4ea4e12c4b5b1405f9b3ccb9f786b1cf97db7d690727cb1bcf871424f"
ROWS = native.ROWS
BATCH = {26: (3,), 55: (2,), 149: (4,), 298: (0, 1)}
ORDERS = ("ABCX", "XBCA", "ACBX", "XCBA")


def tasks(panel):
    need(type(panel) is int and panel in range(5), "invalid panel")
    jobs = []
    for i, source in enumerate(prior.plan.tasks(0)):
        n = panel * 5 + i
        answer = str(86317 + 113 * n)
        jobs.append(
            p.ready.trace.prompts.Task(
                str(1100 + n) + source.key[4:],
                source.prompt.replace(source.expected, answer),
                answer,
                source.limit,
            )
        )
    return jobs


def group(panel, n):
    return [tasks(panel)[i] for i in BATCH[n]]


def specs(first):
    for panel in (1, 2) if first else (3, 4):
        for n in ROWS if panel % 2 else ROWS[::-1]:
            i = (ROWS.index(n) + int(not first)) % 4
            yield panel, n, ORDERS[i] if panel % 2 else ORDERS[i][::-1]


def mandate():
    jobs = [j for panel in range(5) for j in tasks(panel)]
    old = [j for panel in range(4) for j in prior.plan.tasks(panel)]
    for k in ("key", "prompt", "expected"):
        need(
            len({getattr(t, k) for t in jobs} - {getattr(t, k) for t in old}) == 25,
            "overlapping enrollment",
        )
    return {
        "scope": p.scope(
            "strip100_plan",
            "strip100_native",
            "pipe99_plan",
            "native_tiles",
            "native_cpu",
            "native_profile",
            "stream_reference",
            "ready",
            "wave_worker",
        ),
        "parent": PARENT,
        "protocol": PIN,
        "kernel": KERNEL,
        "profile": native.PROFILE,
        "roster": p.ready.identity(jobs),
        "train": [list(x) for x in specs(True)],
        "held": [list(x) for x in specs(False)],
        **p.plan.DENY,
    }


def deps(db):
    rows = [
        p.plan.record(db, "pipe99_" + k) for k in ("lesson", "evidence", "fit", "claim")
    ]
    last = rows[0]
    need(
        all(rows)
        and sha(encode(last["payload"])) == PARENT
        and last["dependencies"] == [x["id"] for x in rows[1:]]
        and last["payload"]["held"]["M"]["next"] == "observe_downstream_after_admission"
        and last["payload"]["retire"] is True
        and all(last["payload"][k] is False for k in p.plan.DENY),
        "missing V99 evidence",
    )
    return [last["id"], rows[1]["id"]]


def load(folder):
    blobs = {
        k: proof.pinned(folder, k, v)
        for k, v in (
            ("protocol.md", PIN),
            ("kernel.json", KERNEL),
            ("profile.json", native.PROFILE),
        )
    }
    profile = proof.training_history._json(blobs["profile.json"])
    kernel = proof.training_history._json(blobs["kernel.json"])
    need(
        kernel["unit"] == native.UNIT
        and kernel["design"] == sha(encode(native.design(profile)))
        and kernel["objects"] == native.build.OBJ_HASH,
        "unsupported binary",
    )
    return blobs, kernel


def rows_for(serial, keys, step, picks):
    if step == 0:
        return [
            [v, i, s, i + 1 == len(serial["ids"][k])]
            for s, k in enumerate(keys)
            for i, v in enumerate(serial["ids"][k])
        ]
    return [
        [t, len(serial["ids"][k]) + step - 1, s, True]
        for s, (k, t) in enumerate(zip(keys, picks, strict=True))
    ]


def execute(e, serial, panel, n, invoke):
    keys = [j.key for j in group(panel, n)]
    need(
        e.batch_cap >= 298 and e.admission_ubatch >= 298 and e.n_vocab == 248320,
        "native capacity",
    )
    e._clear()
    records = []
    picks = []
    for step in range(6):
        rows = rows_for(serial, keys, step, picks)
        picks, cost = invoke(e, rows)
        outputs = [i for i, row in enumerate(rows) if row[-1]]
        hashes = []
        for i, k, t in zip(outputs, keys, picks, strict=True):
            need(
                t == serial["expect"][k][step] if step < 5 else t in serial["stops"],
                "incorrect answer",
            )
            ptr = e.L.llama_get_logits_ith(e.ctx, i)
            need(bool(ptr), "missing logits")
            values = e.np.ctypeslib.as_array(ptr, shape=(e.n_vocab,))
            need(
                e.np.isfinite(values).all() and int(values.argmax()) == t,
                "invalid logits",
            )
            hashes.append(sha(values.tobytes()))
        records.append([sha(encode(rows)), picks, hashes, cost])
    e._clear()
    return records


def collect(model, store, folder):
    load(folder)
    fixed = mandate()
    cpu = base.ref.environment(model)
    with p.locked(store) as db:
        need(
            sha(encode(cpu)) == p.plan.record(db, "pipe99_lesson")["payload"]["cpu"],
            "foreign CPU",
        )
        p.claim(db, "strip100_reference_claim", fixed["scope"], fixed, deps(db))
    jobs = [j for panel in range(5) for j in tasks(panel)]
    with base.ref.backend(model) as (bridge, tok):
        d = {
            "cpu": cpu,
            "scope": sha(encode(fixed)),
            "ids": {j.key: p.ready.render(tok, j) for j in jobs},
            "expect": {j.key: tok.encode(j.expected) for j in jobs},
            "stops": list(tok.eos_token_ids),
            "paths": {},
        }
        for panel in range(5):
            for n in ROWS:
                d["paths"][f"{panel}-{n}"] = execute(
                    bridge._engine, d, panel, n, lambda e, rows: (e._decode(rows), None)
                )
    need(fixed == mandate() and cpu == base.ref.environment(model), "stock drift")
    return d


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("model", "store", "folder"):
        cli.add_argument("--" + arg, type=Path, required=True)
    print(encode(collect(**vars(cli.parse_args()))).decode())
