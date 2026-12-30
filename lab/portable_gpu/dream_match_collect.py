"""One fixed-budget matched trial with two controls and immutable native predictions."""

import argparse
import os
import sys
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_match_worker as backend

plan, ref = backend.plan, backend.ref
p, need = plan.p, plan.need


def scope():
    return {
        **plan.prior.study.collect.scope(),
        **plan.prior.study.audit(),
        **p.scope("stream_lesson", "match", "match_worker", "match_collect"),
    }


def bind(wave, cell, arm, old, tasks, ids, refs):
    need(
        wave["arm"] == arm
        and wave["batches"] == 1
        and wave["arrival"] == old["arrival"]
        and wave["takes"] == old["takes"]
        and wave["kinds"] == old["kinds"]
        and wave["jobs"].keys() == ids.keys()
        and all(wave["jobs"][k]["slot"] == old["jobs"][k]["slot"] for k in ids),
        "unmatched slots or admission",
    )
    for t in tasks:
        k = t.key
        j = wave["jobs"][k]
        tokens = j["tokens"]
        digest, base, reason, answer, ok = refs[p.identity(t)]
        text = "".join(wave["text"][k])
        need(
            ok
            and digest == j["digest"] == sha(encode(ids[k]))
            and reason == j["reason"] == "eos"
            and j["finish"] == "stop"
            and encode(tokens) == encode(base) == encode([x[1] for x in j["worker"]])
            and len(wave["text"][k]) == len(tokens)
            and t.grade(text)
            and sha(encode(text)) == answer,
            "changed response",
        )
    expected = plan.expected(cell, arm, old, ids)
    need(encode(expected) == encode(wave["route"]), "unexpected native intervention")
    offset = int(cell["type"] == "split" and arm == "B")
    need(
        [[b, n + offset * int(n > 0)] for b, n, *_ in old["polls"]]
        == [q[:2] for q in wave["polls"]],
        "changed poll schedule",
    )


def entry(db):
    last, fixed = plan.design(db)
    return [last], {**fixed, "scope": scope()}


def run(model, store):
    native = ref.environment(model)
    raw = plan.prior.study.read("http")
    serial = plan.prior.study.read("serial")
    with p.locked(store) as db:
        deps, design = entry(db)
        need(
            not p.plan.record(db, "match_claim") and native == serial["cpu"],
            "consumed trial or machine drift",
        )
        with ref.backend(model) as (bridge, tok):
            inputs = ref.widths(tok)
            need(inputs == plan.prior.study.read("inputs"), "model input drift")
            target = store / "match"
            target.mkdir(mode=0o700)
            p.claim(db, "match_claim", scope(), design, deps)
            with (target / "plan.json").open("xb") as f:
                f.write(encode(design) + b"\n")
            engine = bridge._engine
            engine.prefill_batch = True
            records = []
            try:
                for i, cell in enumerate(design["cells"]):
                    tasks = p.tasks(cell["seed"], cell["case"])
                    ids = {t.key: inputs[p.identity(t)] for t in tasks}
                    old = plan.source(cell, raw["waves"])
                    for name in cell["order"]:
                        step = len(records)
                        need(step < design["max_waves"], "budget exhausted")
                        print(
                            "wave",
                            step + 1,
                            i,
                            cell["case"],
                            name,
                            file=sys.stderr,
                            flush=True,
                        )
                        record = backend.wave(bridge, tok, cell, name, tasks)
                        packet = encode(record) + b"\n"
                        with (target / f"{step:02}.json").open("xb") as f:
                            f.write(packet)
                            f.flush()
                            os.fsync(f.fileno())
                        need(
                            0 < record["elapsed"] <= design["max_wave_ns"],
                            "wave deadline",
                        )
                        bind(record, cell, name, old, tasks, ids, serial["rows"])
                        records.append(record)
            finally:
                engine.prefill_batch = False
        need(
            ref.environment(model) == native and scope() == design["scope"],
            "runtime changed",
        )
        return {"plan": sha(encode(design)), "cpu": native, "waves": records}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--store", type=Path, required=True)
    cli.add_argument("--collect", action="store_true", required=True)
    args = cli.parse_args()
    print(encode(run(args.model, args.store)).decode())
